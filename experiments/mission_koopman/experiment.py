from pathlib import Path
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path('/home/zn/flap-system-identification')
HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
CONTRACT = ROOT / 'docs/analysis/results/reference_dynamics_data_v1/training_contract'
AXES = ['roll', 'pitch', 'vN', 'vE', 'vD', 'p', 'q', 'r']


def rotate(v, angle):
    x, y = v[..., 0], v[..., 1]
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((c*x+s*y, -s*x+c*y, v[..., 2]), axis=-1)


def load_data(frame, device):
    bundles = []
    for part in ('train', 'validation'):
        table = pd.read_csv(CONTRACT / f'{part}_mode3.csv')
        fields = {key: [] for key in ('y','u','heading','psi','pos')}
        logs = []
        for cache, rows in table.groupby('cache', sort=False):
            with np.load(ROOT / cache) as f:
                origins = rows.origin_index.to_numpy()
                idx = origins[:, None] + np.arange(-25, 51)
                region = origins[:, None] + np.arange(-26,51)
                assert f['valid'][region].all() and not f['reset'][region[:,1:]].any()
                assert (f['nav_state'][region] == 3).all() and (np.diff(f['timestamp_us'][region]) == 20000).all()
                assert (f['timestamp_us'][origins] == rows.origin_timestamp_us).all()
                quat = f['quaternion'][idx].astype('float64')
                quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
                w,x,y,z = np.moveaxis(quat,-1,0)
                roll = np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
                pitch = np.arcsin(np.clip(2*(w*y-z*x),-1,1))
                yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
                psi = yaw[:,25:26] if frame=='local' else np.zeros_like(yaw[:,25:26])
                vel = rotate(f['velocity_n'][idx], psi)
                angle = yaw-psi
                fields['y'].append(np.concatenate((roll[...,None],pitch[...,None],vel,f['rates_b'][idx]),axis=-1))
                fields['heading'].append(np.stack((np.sin(angle),np.cos(angle)),axis=-1))
                fields['psi'].append(psi)
                fields['u'].append(f['references'][idx-1][:,:,[0,1,3]])
                fields['pos'].append(f['position_n'][idx[:,25:]])
                logs.append(rows)
        bundle = {k:torch.tensor(np.concatenate(v),dtype=torch.float32,device=device) for k,v in fields.items()}
        assert all(v.isfinite().all() for v in bundle.values())
        bundle['rows'] = pd.concat(logs,ignore_index=True)
        assert bundle['rows'].window_id.is_unique
        bundles.append(bundle)
    assert set(bundles[0]['rows'].log_id).isdisjoint(bundles[1]['rows'].log_id)
    train = bundles[0]
    ymean, yscale = train['y'].mean((0,1)), train['y'].std((0,1))
    yscale[2:4] = train['y'][:,:,2:4].square().mean().sqrt()
    um, us = train['u'].mean((0,1)), train['u'].std((0,1))
    for bundle in bundles:
        yn = (bundle['y']-ymean)/yscale
        un = (bundle['u']-um)/us
        bundle['x'] = torch.cat((yn,bundle['heading'],un),dim=-1)
        bundle['target'] = yn[:,26:]
        bundle['future'] = un[:,26:]
    return bundles,(ymean,yscale,um,us)


class Model(nn.Module):
    def __init__(self, kind, h):
        super().__init__()
        self.kind = kind
        self.enc = nn.GRU(13, h, batch_first=True)
        n = h+8
        self.drift = nn.Linear(n,n)
        nn.init.normal_(self.drift.weight,std=.003)
        nn.init.zeros_(self.drift.bias)
        self.input = None if kind=='autonomous' else nn.Linear(3,n,bias=False)
        if self.input is not None:
            nn.init.normal_(self.input.weight,std=.003)
        if kind=='nonlinear':
            self.residual = nn.Sequential(nn.Linear(n+3,n),nn.Tanh(),nn.Linear(n,n))
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)

    def encode(self, x):
        return self.enc(x)[1][0]

    def forward(self, hist, controls):
        z = torch.cat((hist[:,-1,:8],self.encode(hist)),dim=1)
        if self.kind=='nonlinear':
            out = []
            for u in controls.unbind(1):
                z = z+self.drift(z)+self.input(u)+self.residual(torch.cat((z,u),dim=-1))
                out.append(z)
            return torch.stack(out,1)
        # Parallel prefix of affine updates with a shared transition.
        a = torch.eye(z.shape[1],device=z.device)+self.drift.weight
        force = self.drift.bias.expand(z.shape[0],50,-1)
        if self.input is not None:
            force = force+self.input(controls)
        out = torch.cat((z[:,None],force),dim=1)
        offset = 1
        while offset < out.shape[1]:
            tail = out[:,offset:]+out[:,:-offset]@a.T
            out = torch.cat((out[:,:offset],tail),dim=1)
            offset *= 2
            if offset<out.shape[1]:
                a = a@a
        return out[:,1:]


def train_one(train, stats, frame, kind, h, steps, dest, device):
    torch.manual_seed(17)
    model = Model(kind,h).to(device)
    rng = torch.Generator().manual_seed(17)
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    offsets = torch.arange(26,device=device)
    curve = []
    start = time.monotonic()
    losses = []
    for step in range(steps):
        frac = max(0, 2*(step+1)/steps-1)
        opt.param_groups[0]['lr'] = .0001+.0009*(1+math.cos(math.pi*frac))/2
        ids = torch.randint(len(train['x']), (32,), generator=rng).to(device)
        k = torch.randint(1,51,(32,),generator=rng).to(device)
        sequence = train['x'][ids]
        pred = model(sequence[:,:26],train['future'][ids])
        teacher = model.encode(sequence[torch.arange(32,device=device)[:,None],k[:,None]+offsets])
        physical = (pred[:,:,:8]-train['target'][ids]).square().mean()
        latent = (pred[torch.arange(32,device=device),k-1,8:]-teacher).square().mean()
        opt.zero_grad()
        (physical+.1*latent).backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(torch.stack((physical.detach(),latent.detach())))
        if (step+1)%min(400,steps)==0:
            curve.append([step+1,*torch.stack(losses).mean(0).tolist()])
            losses.clear()
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/f'{frame}_{kind}_{h}.pt'
    if path.exists(): raise FileExistsError(path)
    torch.save(dict(model=model.state_dict(),stats=[s.cpu() for s in stats],steps=steps,curve=curve,seconds=time.monotonic()-start),path)
    print(path.name,curve,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('frame');p.add_argument('kind');p.add_argument('widths',nargs='+',type=int)
    p.add_argument('--steps',type=int,default=1600);p.add_argument('--device',default='cpu')
    p.add_argument('--dest',type=Path,default=OUT)
    args=p.parse_args()
    torch.set_num_threads(1)
    data,stats=load_data(args.frame,args.device)
    for width in args.widths:
        train_one(data[0],stats,args.frame,args.kind,width,args.steps,args.dest,args.device)
