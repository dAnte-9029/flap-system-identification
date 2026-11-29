import argparse
import math
import time

import pandas as pd
import torch
from torch import nn

from common import OUT, Model, load_data


class PhysicalAffine(Model):
    """Reuse the original parallel affine propagator with zero learned coordinates."""
    def __init__(self):
        nn.Module.__init__(self)
        self.kind='no_hidden'
        self.drift=nn.Linear(8,8)
        nn.init.normal_(self.drift.weight,std=.003)
        nn.init.zeros_(self.drift.bias)
        self.input=nn.Linear(3,8,bias=False)
        nn.init.normal_(self.input.weight,std=.003)

    def encode(self,x):
        return x.new_empty((len(x),0))


def make(kind):
    if kind=='no_hidden': return PhysicalAffine()
    return Model('koopman' if kind=='no_consistency' else kind,16)


def rate(step):
    if step<=1600:
        frac=max(0,2*step/1600-1)
        return .0001+.0009*(1+math.cos(math.pi*frac))/2
    return .0001+.0004*(1+math.cos(math.pi*(step-1601)/1599))/2


def fit(kind,seed):
    if not (OUT/'frozen_complete.json').is_file():
        raise RuntimeError('Complete the frozen analyses before training')
    device='cuda'
    torch.set_num_threads(1)
    (train,_),stats=load_data('local',device)
    torch.manual_seed(seed)
    net=make(kind).to(device)
    rng=torch.Generator().manual_seed(seed)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    rows=torch.arange(32,device=device)
    offsets=torch.arange(26,device=device)
    path=OUT/'weights';path.mkdir(exist_ok=True)
    if any((path/f'{kind}_{seed}_{n}.pt').exists() for n in (1600,3200)):
        raise FileExistsError('Saved arm exists')
    losses=[];curve=[];start=time.monotonic()
    for step in range(1,3201):
        opt.param_groups[0]['lr']=rate(step)
        ids=torch.randint(len(train['x']),(32,),generator=rng).to(device)
        k=torch.randint(1,51,(32,),generator=rng).to(device)
        seq=train['x'][ids]
        pred=net(seq[:,:26],train['future'][ids])
        phys=(pred[:,:,:8]-train['target'][ids]).square().mean()
        loss=phys
        if kind in ['koopman','nonlinear']:
            teacher=net.encode(seq[rows[:,None],k[:,None]+offsets])
            latent=(pred[rows,k-1,8:]-teacher).square().mean()
            loss=loss+.1*latent
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(phys.detach())
        if step%400==0:
            curve.append([step,torch.stack(losses).mean().item()])
            losses.clear()
        if step in [1600,3200]:
            torch.save(dict(model=net.state_dict(),kind=kind,seed=seed,steps=step,curve=curve,
                            seconds=time.monotonic()-start,stats=[x.cpu() for x in stats]),path/f'{kind}_{seed}_{step}.pt')
            print(kind,seed,step,curve[-1],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind');parser.add_argument('seed',type=int)
    args=parser.parse_args()
    fit(args.kind,args.seed)
