"""Fixed V20 sampling, objective and schedule; atomic 400-update restart points."""
import argparse
import hashlib
import os
import time
import numpy as np
import pandas as pd
import torch
from mechanism_v21 import Mechanism, OUT, v16
from inventory import jobs
from fit_final import trainer

def save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,path)

def run(arm,seed,fold):
    tag=f'{arm}_{seed}'+('' if fold is None else f'_fold{fold}')
    weight=OUT/'weights'/f'{tag}.pt'
    archive=OUT/'predictions'/f'{tag}.npy'
    partial=OUT/'resume'/f'{tag}.pt'
    if weight.exists() and archive.exists(): return
    b,r=v16.data('train')
    assert (len(r),r.date.nunique(),r.flight.nunique())==(32086,12,73)
    ref,stats,clock=trainer.frozen(seed,fold)
    if fold is None:
        db,dr=v16.data('dev')
        dr=dr.query("scope=='new_mission'")
        assert (len(dr),dr.date.nunique(),dr.flight.nunique())==(15727,5,34)
        assert set(dr.date).isdisjoint(r.date)
        db=trainer.take(db,dr.index)
    else:
        held=r.fold==fold
        assert r[held].date.nunique()==4 and set(r[held].date).isdisjoint(r[~held].date)
        db=trainer.take(b,np.flatnonzero(held))
        b,r=trainer.take(b,np.flatnonzero(~held)),r[~held].reset_index(drop=True)
    net=Mechanism(arm,seed).cuda()
    if not weight.exists():
        h,t=trainer.encoded(ref,b)
        y=(v16.fit.tensor(b['y'][:,26:])-ref.ym)/ref.ys
        w=v16.fit.tensor(np.asarray(stats['weights'],dtype='f4'))
        plans,_=v16.fit.sampling_plan(r,seed,8000,False)
        digest=hashlib.sha256(b''.join(p[2].astype('<i8').tobytes() for p in plans.values())).hexdigest()
        if fold is None: assert digest==v16.ck(v16.AB_PHASE,seed)['sample_sha']
        lr=torch.tensor(v16.fit.schedule(1),device='cuda')
        opt=torch.optim.Adam(net.parameters(),lr=lr,capturable=True,fused=True)
        start=1
        logs=[]
        if partial.exists():
            ck=torch.load(partial,map_location='cpu',weights_only=False)
            assert (arm,seed,fold,digest)==tuple(ck[k] for k in ('arm','seed','fold','sample_sha'))
            net.load_state_dict(ck['network'])
            opt.load_state_dict(ck['optimizer'])
            lr=opt.param_groups[0]['lr']=opt.param_groups[0]['lr'].cuda()
            logs,start=ck['logs'],ck['step']+1
        t0=time.monotonic()
        elapsed=logs[-1]['seconds'] if logs else 0
        for bs,(indices,_,_,first) in plans.items():
            lo=max(start-first,0)
            if lo>=len(indices): continue
            ix=torch.zeros(bs,device='cuda',dtype=torch.long)
            total=torch.zeros((),device='cuda')
            def update():
                opt.zero_grad(set_to_none=False)
                loss=((net(h[ix],t[ix])-y[ix]).square()*w).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                total.add_(loss.detach())
            for j in range(lo,len(indices)):
                k=first+j
                ix.copy_(indices[j])
                lr.fill_(v16.fit.schedule(k))
                if j==lo: update()
                elif j==lo+1:
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph): update()
                    graph.replay()
                else: graph.replay()
                if k%400==0:
                    val=total.item()/400
                    assert np.isfinite(val) and int(next(iter(opt.state.values()))['step'])==k
                    logs.append(dict(step=k,l2=val,seconds=elapsed+time.monotonic()-t0,lr=lr.item()))
                    total.zero_()
                    state=dict(network=net.state_dict(),arm=arm,seed=seed,fold=fold,stats=stats,clock=clock,step=k,sample_sha=digest)
                    save(dict(**state,optimizer=opt.state_dict(),logs=logs),partial)
                    pd.DataFrame(logs).to_csv(OUT/'logs'/f'{tag}.csv',index=False)
            del graph
        save(state,weight)
    else:
        net.load_state_dict(torch.load(weight,map_location='cpu',weights_only=False)['network'])
    ref.net=net.eval()
    pred=trainer.predict(ref,db)
    with archive.with_suffix('.tmp').open('wb') as f: np.save(f,pred)
    archive.with_suffix('.tmp').replace(archive)
    partial.unlink(missing_ok=True)
    print(tag,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--phase',type=int,required=True)
    ap.add_argument('--dense-windows',action='store_true')
    args=ap.parse_args()
    for folder in ('weights','predictions','logs','resume'): (OUT/folder).mkdir(exist_ok=True)
    print(v16.fit.gpu(),flush=True)
    for arm,seed,fold,phase,action in jobs():
        if phase==args.phase and action=='train' and (not arm.endswith(('b100','b200')) or args.dense_windows):
            run(arm,seed,fold)
