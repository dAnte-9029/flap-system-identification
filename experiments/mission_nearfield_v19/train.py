"""V19 matched frozen-head and end-to-end training on the Mission roster."""
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from nearfield import HERE, STEPS, NearField, LocalHead, DenseEight, base_features, frozen, v16
from trajectory.position_loss import fit_position_scale, local_displacement, position_loss, POSITION_WEIGHT


def take(b,rows):
    return {k:v[rows] for k,v in b.items()}


@torch.no_grad()
def encoded(model,b):
    return model.encode_inputs(*v16.fit.input_args(b))


@torch.no_grad()
def features(b,r,seed,oof,base_fold=None):
    chunks=[]
    for fold in (range(3) if oof else [None]):
        rows=np.flatnonzero(r.fold==fold) if oof else np.arange(len(r))
        model,stats,_=frozen(seed,fold if oof else base_fold)
        for ids in np.array_split(rows,max(1,len(rows)//512)):
            batch=take(b,ids)
            h,t=encoded(model,batch)
            base,local=base_features(model.net.baseline,h,t)
            old=model.net.correction(model.net.waveform(h),base)
            base[:,:STEPS,5:]+=old
            pred=base[:,:STEPS]*model.ys+model.ym
            target=(v16.fit.tensor(batch['y'][:,26:26+STEPS])-pred)/model.ys
            weight=torch.tensor(stats['weights'],device='cuda').expand(len(ids),-1)
            chunks.append((ids,h,local,target,weight))
    order=np.argsort(np.concatenate([c[0] for c in chunks]))
    return tuple(torch.cat([c[i] for c in chunks])[order] for i in range(1,5))


def optimize(net,rows,seed,objective,tag):
    lr=torch.tensor(v16.fit.schedule(1),device='cuda')
    opt=torch.optim.Adam(net.parameters(),lr=lr,capturable=True,fused=True)
    plans,_=v16.fit.sampling_plan(rows,seed,8000,False)
    digest=hashlib.sha256(np.concatenate([p[2].ravel() for p in plans.values()]).astype('<i8').tobytes()).hexdigest()
    if len(rows)==32086:
        assert digest==v16.ck(v16.AB_PHASE,seed)['sample_sha']
    logs=[]
    start=time.monotonic()
    for bs,(indices,_,_,first) in plans.items():
        ix=torch.zeros(bs,device='cuda',dtype=torch.long)
        total=torch.zeros(2,device='cuda')
        def update():
            opt.zero_grad(set_to_none=False)
            loss,aux=objective(ix)
            (loss+aux).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total.add_(torch.stack([loss.detach(),aux.detach()]))
        for j,index in enumerate(indices):
            k=first+j
            ix.copy_(index)
            lr.fill_(v16.fit.schedule(k))
            if j==0:
                update()
            elif j==1:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    update()
                graph.replay()
            else:
                graph.replay()
            if k%400==0:
                values=total.cpu().numpy()/400
                assert np.isfinite(values).all() and int(next(iter(opt.state.values()))['step'])==k
                logs.append(dict(step=k,l2=values[0],weighted_position=values[1],lr=lr.item(),seconds=time.monotonic()-start))
                total.zero_()
        del graph
    pd.DataFrame(logs).to_csv(HERE/'logs'/f'{tag}.csv',index=False)
    return digest


@torch.inference_mode()
def predict(model,b):
    parts=[]
    for rows in np.array_split(np.arange(len(b['y'])),1+len(b['y'])//256):
        batch=take(b,rows)
        parts.append(model(*v16.fit.input_args(batch)).cpu().numpy())
    result=np.concatenate(parts)
    assert np.isfinite(result).all()
    return result


def run(arm,seed,fold=None):
    joint=arm.startswith('joint')
    position=arm.endswith('_pos')
    propagate='prop' in arm
    assert fold is None or joint or 'insample' in arm
    tag=f'{arm}_{seed}'+('' if fold is None else f'_fold{fold}')
    b,r=v16.data('train')
    if fold is None:
        db,dr=v16.data('dev')
        test=np.flatnonzero(dr.scope=='new_mission')
        db=take(db,test)
    else:
        test=np.flatnonzero(r.fold==fold)
        db=take(b,test)
        learn=np.flatnonzero(r.fold!=fold)
        b,r=take(b,learn),r.iloc[learn].reset_index(drop=True)
    model,stats,clock=frozen(seed,fold)
    if joint:
        # Use the same seeded A+C initialization as V2. The original B starts at zero.
        torch.manual_seed(seed)
        base=v16.build(v16.AB_PHASE).baseline.cuda()
        head=(DenseEight() if arm=="joint_dense8" else LocalHead(propagate)).cuda()
        net=NearField(base,head).cuda()
        h,t=encoded(model,b)
        y=(v16.fit.tensor(b['y'][:,26:])-model.ym)/model.ys
        w=v16.fit.tensor(np.asarray(stats['weights'],dtype='f4'))
        loc=local_displacement(b['pos'],b['psi'])
        scale=fit_position_scale(loc,b['y'][:,25,2:5])
        pos=v16.fit.tensor(loc)
        scales=v16.fit.tensor(scale)
        def objective(ix):
            pred=net(h[ix],t[ix])
            loss=((pred-y[ix]).square()*w).mean()
            aux=POSITION_WEIGHT*position_loss(pred*model.ys+model.ym,pos[ix],scales) if position else loss.new_zeros(())
            return loss,aux
        digest=optimize(net,r,seed,objective,tag)
    else:
        h,local,y,w=features(b,r,seed,'oof' in arm,fold)
        torch.manual_seed(seed)
        head=LocalHead(propagate).cuda()
        def objective(ix):
            loss=((head(h[ix],local[ix])-y[ix]).square()*w[ix,None]).mean()
            return loss,loss.new_zeros(())
        digest=optimize(head,r,seed,objective,tag)
        # Check that folding B into the unified linear readout preserves the trained function.
        dh,dt=encoded(model,take(db,slice(0,32)))
        raw,dl=base_features(model.net.baseline,dh,dt)
        before=model.net(dh,dt)[:,:STEPS]+head(dh,dl)
        head.merge_b(model.net)
        net=NearField(model.net.baseline,head)
        torch.testing.assert_close(before,net(dh,dt)[:,:STEPS],atol=2e-5,rtol=2e-5)
        scale=None
    model.net=net.eval()
    torch.save(dict(network=net.state_dict(),arm=arm,seed=seed,fold=fold,stats=stats,clock=clock,
                    step=8000,sample_sha=digest,pos_scale=scale),HERE/'weights'/f'{tag}.pt')
    pred=predict(model,db)
    np.save(HERE/'predictions'/f'{tag}.npy',pred)
    ref=v16.archived(v16.AB_PHASE,seed)[test] if fold is None else np.load(v16.PRED/f'{v16.AB_PHASE}_fold{fold}.npz')['pred']
    if not joint:
        np.testing.assert_allclose(pred[:,10:],ref[:,10:],atol=3e-5,rtol=2e-5)
    # Development/held-day parity table for the seed-17 gate.
    rows=(dr.iloc[test] if fold is None else v16.roster('train').iloc[test]).reset_index(drop=True)
    from support import rotate
    records=[]
    for name,p in [('model',pred),('V2',ref)]:
        err=(p-db['y'][:,26:])**2
        pe=((.02*rotate(p[:,:,2:5],-db['psi'])).cumsum(1)-db['pos'])**2
        for (day,flight),ii in rows.groupby(['date','flight']).indices.items():
            for label,sl in [('near',slice(0,5)),('near2',slice(5,10)),('all',slice(None))]:
                a=err[ii,sl].mean((0,1))
                records.append((name,day,flight,label,np.sqrt(a[2:5].sum()),np.sqrt(a[5:].sum()),np.sqrt(pe[ii,sl].sum(-1).mean())))
    d=pd.DataFrame(records,columns='arm date flight band speed rate position'.split())
    d.to_csv(HERE/'results'/f'{tag}_gate.csv',index=False)
    print(tag,d.groupby(['arm','date','band'])[['speed','rate','position']].mean().groupby(['arm','band']).mean().round(5).to_string(),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('arms',nargs='+',choices=['joint_dense8','frozen_insample_prop','frozen_insample_direct','frozen_oof_direct','frozen_oof_prop','joint_direct','joint_prop','joint_prop_pos'])
    ap.add_argument('--seeds',nargs='+',type=int,default=[17])
    ap.add_argument('--fold',type=int)
    args=ap.parse_args()
    v16.fit.gpu()
    for seed in args.seeds:
        for arm in args.arms:
            run(arm,seed,args.fold)
