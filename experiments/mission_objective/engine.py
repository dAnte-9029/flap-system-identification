"""Mission round eight: unchanged normalization, balanced loss and paired continuations."""
import argparse
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
V7 = HERE.parent / 'mission_phase_optimization'
sys.path.insert(0,str(V7))
import dynamics as v7
from common import full_scores
from metrics_v7 import predict

OUT = Path(os.environ.get('MISSION_V8_OUT',HERE)).resolve()
WEIGHTS, RESULTS, LOGS = OUT/'weights', OUT/'results', OUT/'logs'
MAIN = ('M5','M6','AngTanh')
BASE = ('GRU','GRUphase','TCN','TCNphase','Transformer','Transformerphase')
SEEDS = (17,23,42)
STEPS = range(400,3201,400)
AXES, METRICS = v7.AXES, v7.AXES+v7.VECTOR


def uses_phase(model):
    return model in MAIN or model.endswith('phase')


def make(model):
    if model in MAIN or model in ('GRU','GRUphase'):
        return v7.make(model)
    from baselines import SequenceBaseline
    return SequenceBaseline(model)


def loss_weights(train,stats,loss):
    loss=loss.removesuffix('event')
    y=train['y'][:,:,2:4].double()
    centered=(y-y.mean((0,1))).square().mean().sqrt()
    raw={'L0':1.,'L1':10.,'L2':(stats[1][2].item()/centered.item())**2}[loss]
    weights=stats[1].new_tensor([1,1,raw,raw,1,1,1,1])
    return weights*(8/weights.sum())


def rate(step,schedule):
    if step<=1600 or schedule=='S0':
        return v7.prior.rate(step)
    if schedule=='S1':
        return .0001
    if schedule=='S2':
        return .00001+.00009*(1+math.cos(math.pi*(step-1601)/1599))/2
    raise ValueError(schedule)


def identifier(model,loss,schedule,seed):
    return f'{model}_{loss}_{schedule}_{seed}'


def training(model,loss,schedule,seed,train,stats,clock,paired):
    tag=identifier(model,loss,schedule,seed)
    dev=train['x'].device
    torch.manual_seed(seed)
    net=make(model).to(dev)
    opt=torch.optim.Adam(net.parameters(),lr=rate(1,schedule))
    rng=torch.Generator().manual_seed(seed)
    first,seconds=1,0.
    if paired:
        assert model in MAIN and loss=='L0' and schedule in ('S0','S1','S2')
        start=torch.load(v7.path(model,seed,1600),weights_only=True,map_location='cpu')
        net.load_state_dict(start['network'])
        opt.load_state_dict(start['optimizer'])
        rng.set_state(start['sampler_rng'])
        torch.set_rng_state(start['cpu_rng'])
        torch.cuda.set_rng_state(start['cuda_rng'],dev)
        first,seconds=1601,start['seconds']
    hist=train['x'][:,:26]
    u=train['future']
    if uses_phase(model):
        u=torch.cat((u,clock(hist,u,train['origin_phase_hz'])),dim=-1)
    weights=loss_weights(train,stats,loss)
    spike_weight=None
    if loss.endswith('event'):
        import json
        threshold=json.loads((V7/'results/p_thresholds.json').read_text())['abs_grid_delta_p_rad_s']
        spike=train['y'][:,25:,5].diff(dim=1).abs()>=threshold
        spike_weight=(1.+spike.float())/(1.+spike.float().mean())
    rows=torch.arange(32,device=dev)
    offsets=torch.arange(26,device=dev)
    logs=[]
    recent=[]
    torch.cuda.synchronize()
    t0=time.perf_counter()
    for step in range(first,3201):
        opt.param_groups[0]['lr']=rate(step,schedule)
        idx=torch.randint(len(hist),(32,),generator=rng).to(dev)
        k=torch.randint(1,51,(32,),generator=rng).to(dev)
        pred=net(hist[idx],u[idx])
        se=(pred[:,:,:8]-train['target'][idx]).square()
        physical=se.mean() if loss=='L0' else (se*weights).mean()
        if spike_weight is not None:
            physical=physical+(se[:,:,5]*(spike_weight[idx]-1.)).mean()*weights[5]/8
        latent=physical.new_zeros(())
        if model in MAIN:
            target=net.encode(train['x'][idx[:,None],k[:,None]+offsets])
            latent=(pred[rows,k-1,8:]-target).square().mean()
        objective=physical+.1*latent if model in MAIN else physical
        opt.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        recent.append(torch.cat((physical.detach()[None],latent.detach()[None],se.detach().mean((0,1)))))
        if step%400==0:
            vals=torch.stack(recent).mean(0).tolist()
            logs.append(dict(model=model,loss=loss,schedule=schedule,seed=seed,step=step,lr=rate(step,schedule),
                             seconds=seconds+time.perf_counter()-t0,physical=vals[0],latent=vals[1],**dict(zip(AXES,vals[2:]))))
            recent.clear()
            ck=dict(model=model,loss=loss,schedule=schedule,seed=seed,step=step,network=net.state_dict(),
                    stats=[s.cpu() for s in stats],seconds=logs[-1]['seconds'],optimizer=opt.state_dict(),
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),sampler_rng=rng.get_state())
            dest=WEIGHTS/f'{tag}_{step}.pt'
            tmp=dest.with_suffix('.tmp')
            torch.save(ck,tmp)
            tmp.replace(dest)
            pd.DataFrame(logs).to_csv(LOGS/f'{tag}.csv',index=False)
    return tag


@torch.inference_mode()
def evaluate(tag,validation,stats,model,loss,schedule,seed,paired):
    tape=validation['future']
    if uses_phase(model):
        clock=v7.prior.PhaseClock(stats)
        tape=torch.cat((tape,clock(validation['x'][:,:26],tape,validation['origin_phase_hz'])),dim=-1)
    rows=[]
    net=make(model).eval()
    for step in STEPS:
        if paired and step<=1600:
            continue
        ck=torch.load(WEIGHTS/f'{tag}_{step}.pt',weights_only=True,map_location='cpu')
        net.load_state_dict(ck['network'])
        values=predict(net,validation,tape)*stats[1]+stats[0]
        for record in full_scores(values.numpy(),validation,model,'logged'):
            rows.append(dict(record,loss=loss,schedule=schedule,seed=seed,step=step))
    pd.DataFrame(rows).to_csv(RESULTS/f'flight_{tag}.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('runs',nargs='+',help='model:loss:schedule:seed')
    p.add_argument('--paired',action='store_true')
    p.add_argument('--eval-only',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    for d in (WEIGHTS,RESULTS,LOGS):
        d.mkdir(exist_ok=True,parents=True)
    (train,_),gs=v7.prior.load_split('cuda')
    (_,val),cs=v7.prior.load_split('cpu')
    clock=v7.prior.PhaseClock(gs).cuda()
    for code in args.runs:
        model,loss,schedule,seed=code.split(':')
        seed=int(seed)
        assert model in MAIN+BASE and seed in SEEDS
        tag=identifier(model,loss,schedule,seed)
        if not args.eval_only:
            assert not (WEIGHTS/f'{tag}_3200.pt').exists(),tag
            training(model,loss,schedule,seed,train,gs,clock,args.paired)
        evaluate(tag,val,cs,model,loss,schedule,seed,args.paired)
        print(tag,'completed',flush=True)
