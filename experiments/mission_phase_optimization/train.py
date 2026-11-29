import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from dynamics import AXES, BASELINES, CFG, MODELS, RESULT, STEPS, WEIGHTS, make, path, plan, prior


def fit(model,seed,train,stats,clock,resume=None,stop=None):
    if model not in MODELS:
        raise ValueError(model)
    stop = CFG['steps'] if stop is None else stop
    if stop not in STEPS:
        raise ValueError(stop)
    device=train['x'].device
    torch.manual_seed(seed)
    net=make(model).to(device)
    rng=torch.Generator().manual_seed(seed)
    optimizer=torch.optim.Adam(net.parameters(),lr=prior.rate(1))
    rows=torch.arange(CFG['batch'],device=device)
    offset=torch.arange(26,device=device)
    hist=train['x'][:,:26]
    tape=plan(model,train,clock)
    weights=hist.new_tensor([1,1,2,2,2,1,1,1])
    first,elapsed,logs=1,0.,[]
    if resume:
        ck=torch.load(resume,map_location='cpu',weights_only=True)
        assert (ck['kind'],ck['seed'])==(model,seed)
        net.load_state_dict(ck['network'])
        optimizer.load_state_dict(ck['optimizer'])
        rng.set_state(ck['sampler_rng'])
        torch.set_rng_state(ck['cpu_rng'])
        torch.cuda.set_rng_state(ck['cuda_rng'],device)
        logs=list(ck['log'])
        first,elapsed=ck['step']+1,ck['seconds']
    if first>stop or any(path(model,seed,k).exists() for k in STEPS if first<=k<=stop):
        raise FileExistsError(f'No new interval for {model} {seed} {first}..{stop}')
    logpath=RESULT/'training'/f'{model}_{seed}.csv'
    torch.cuda.synchronize(device)
    start=time.perf_counter()
    track=[]
    for step in range(first,stop+1):
        optimizer.param_groups[0]['lr']=prior.rate(step)
        ids=torch.randint(len(hist),(len(rows),),generator=rng).to(device)
        k=torch.randint(1,51,(len(rows),),generator=rng).to(device)
        pred=net(hist[ids],tape[ids])
        squared=(pred[:,:,:8]-train['target'][ids]).square()
        physical=squared.mean()
        objective=(squared*weights).sum(-1).mean()/weights.sum() if model=='M6vel2' else physical
        latent=physical.new_zeros(())
        if model not in BASELINES:
            teacher=net.encode(train['x'][ids[:,None],k[:,None]+offset])
            latent=(pred[rows,k-1,8:]-teacher).square().mean()
            objective=objective+CFG['consistency']*latent
        optimizer.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),CFG['gradient_clip'],error_if_nonfinite=True)
        optimizer.step()
        track.append(torch.cat((physical.detach()[None],latent.detach()[None],squared.detach().mean((0,1)))))
        if step%CFG['interval']==0:
            means=torch.stack(track).mean(0).tolist()
            seconds=elapsed+time.perf_counter()-start
            logs.append(dict(step=step,seconds=seconds,lr=prior.rate(step),physical_mse=means[0],
                             latent_mse=means[1],**dict(zip(AXES,means[2:]))))
            track.clear()
            state=dict(kind=model,seed=seed,step=step,network=net.state_dict(),optimizer=optimizer.state_dict(),
                       sampler_rng=rng.get_state(),cpu_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state(device),stats=[a.cpu() for a in stats],
                       seconds=seconds,log=logs)
            dest=path(model,seed,step)
            tmp=dest.with_suffix('.tmp')
            torch.save(state,tmp)
            tmp.replace(dest)
            pd.DataFrame(logs).to_csv(logpath,index=False)
            print(model,seed,step,round(means[0],5),round(seconds,2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+',help='MODEL:SEED')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--stop',type=int)
    args=parser.parse_args()
    if args.resume and len(args.runs)!=1:
        parser.error('resume takes one run')
    torch.set_num_threads(1)
    (train,_),stats=prior.load_split('cuda')
    clock=prior.PhaseClock(stats).cuda()
    WEIGHTS.mkdir(parents=True,exist_ok=True)
    (RESULT/'training').mkdir(parents=True,exist_ok=True)
    for run in args.runs:
        model,seed=run.split(':')
        fit(model,int(seed),train,stats,clock,args.resume,args.stop)
