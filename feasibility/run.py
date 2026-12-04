"""V10 development experiments. Outputs contain aggregates only."""
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from adapter import HERE,TREES,Adapter,members

OUT=HERE/'results'
CACHE=TREES/'periodic-dynamics-architecture-comparison-v2/experiments/periodic_architecture_v2/results/cache'
AX=['vN','vE','vD','p','q','r']
CH=['motor','common','diff','rudder']
DIR=np.array([[1,0,0,0],[0,1,1,0],[0,1,-1,0],[0,0,0,1]],dtype='f')
def coords(u):
    return np.stack([u[...,0], (u[...,1]+u[...,2])/2,(u[...,1]-u[...,2])/2,u[...,3]],-1)
def read(split):
    d=CACHE/split
    return (pd.read_parquet(d/'windows.parquet'),*[np.load(d/(k+'.npy'),mmap_mode='r') for k in ['hRAW','u']])
def subset(ids,n):
    return np.concatenate([g.index[np.linspace(0,len(g)-1,min(n,len(g)),dtype=int)] for _,g in ids.groupby('flight')])
def avg(x,flights):
    return pd.DataFrame(x).groupby(np.asarray(flights)).mean().mean().values
def observed(split,ids,steps):
    ys=np.full((len(ids),len(steps),6),np.nan)
    times=np.full((len(ids),len(steps),2),np.nan)
    phases=np.full(len(ids),np.nan)
    for tr,g in ids.reset_index(drop=True).groupby('trace'):
        with np.load(CACHE/split/(tr+'.npz')) as f:
            origin=g.decision_us.values*1e-6
            phases[g.index]=f['phiw'][f['pubw'].searchsorted(origin,'right')-1]
            for j,c in enumerate('vw'):
                t=f['t'+c]
                for k,n in enumerate(steps):
                    target=origin+n*.02
                    right=t.searchsorted(target).clip(1,len(t)-1)
                    ix=right-(abs(t[right-1]-target)<abs(t[right]-target))
                    ix=np.minimum(ix,t.searchsorted(origin+2.,'right')-1)
                    ok=(abs(t[ix]-target)<=.012)&f['good'+c][ix]&(t[ix]>origin)
                    times[g.index[ok],k,j]=(t[ix[ok]]-origin[ok])*50
                    ys[g.index[ok],k,3*j:3*j+3]=f['raw'+c][ix[ok]]
    return phases,ys,times

def matched(split,ids,h,u,scale,cs):
    # Thin windows to disjoint histories and targets before pairing.
    keep=[]
    for _,g in ids.sort_values('decision_us').groupby('flight'):
        last=-np.inf
        for row in g.itertuples():
            if row.decision_us-last>600000:
                keep.append(row.Index)
                last=row.decision_us
    sel=np.array(keep)
    ph,ys,_=observed(split,ids.iloc[sel],[5,10])
    hist=h[sel]/scale
    d=cdist(hist.reshape(len(sel),-1),hist.reshape(len(sel),-1))/np.sqrt(hist.shape[1]*hist.shape[2])
    i,j=np.where(np.triu(d<=.5,1))
    valid=(ids.flight.values[sel[i]]!=ids.flight.values[sel[j]])&(np.cos(ph[i]-ph[j])>=np.cos(np.pi/6))
    i,j=i[valid],j[valid]
    records=[]
    for k,n in enumerate([5,10]):
        tape=coords(u[sel,:n])/cs
        for c in range(4):
            z=tape[i]-tape[j]
            other=np.delete(z,c,axis=2)
            ok=(np.sqrt((other**2).mean(1)).max(1)<=.25)&(abs(z[:,:,c].mean(1))>=.2)
            used=set()
            for a in np.flatnonzero(ok)[np.argsort(d[i[ok],j[ok]],kind='stable')]:
                l,r=i[a],j[a]
                if l in used or r in used: continue
                used.update([l,r])
                obs=(ys[l,k]-h[sel[l],-1,:6])-(ys[r,k]-h[sel[r],-1,:6])
                records.append([split,n,c,sel[l],sel[r],d[l,r],z[a,:,c].mean()*cs[c],*obs])
    return pd.DataFrame(records,columns=['split','step','c','i','j','distance','dose',*AX])

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    tr,ht,ut=read('train')
    va,h,u=read('validation')
    assert set(tr.flight).isdisjoint(va.flight)
    models=members()
    base=Adapter(next(models.itertuples()))
    scale=base.scale.numpy()
    np.testing.assert_allclose(ht.std((0,1),dtype='d').clip(.05),scale,rtol=1e-6)
    cs=coords(ut).std((0,1),dtype='d')
    bounds=np.quantile(ut.reshape(-1,4),[.01,.99],axis=0)
    allpairs=pd.concat([matched(s,*args,scale,cs) for s,args in [('train',(tr,ht,ut)),('validation',(va,h,u))]],ignore_index=True)
    pairs=allpairs.query("split=='validation'").copy()
    counts=allpairs.groupby(['split','step','c']).size().reindex(pd.MultiIndex.from_product([['train','validation'],[5,10],range(4)],names=['split','step','c']),fill_value=0)
    counts.rename('observational_pairs').to_csv(OUT/'matches.csv')
    ix=subset(va,16)
    flights=va.flight.values[ix]
    ftrain=ht[:,-1,:]/scale
    joint=cKDTree(ftrain)
    state_tree=cKDTree(ftrain[:,:6])
    state_dist=np.empty(len(tr))
    dist=np.empty(len(tr))
    for flight,g in tr.groupby('flight'):
        state_dist[g.index]=cKDTree(ftrain[tr.flight!=flight,:6]).query(ftrain[g.index,:6])[0]
        dist[g.index]=cKDTree(ftrain[tr.flight!=flight]).query(ftrain[g.index])[0]
    limit=np.quantile(dist,.99)
    state_limit=np.quantile(state_dist,.99)
    state_bounds=np.quantile(ht[:,-1,:6],[.01,.99],axis=0)
    hist=torch.tensor(h[ix])
    commands=torch.tensor(u[ix])
    initial=hist[:,-1,6:10].numpy()
    constant=hist[:,-1:,6:10].expand(-1,25,-1)
    steps=[1,5,10,25,50,100]
    _,target,times=observed('validation',va.iloc[ix],steps)
    eps=.1*cs
    masks=[]; distances=[]
    for c,vec in enumerate(DIR):
        mask=np.ones(len(ix),bool); ds=[]
        for sign in [-1,1]:
            feature=hist[:,-1].numpy().copy()
            feature[:,6:10]+=sign*eps[c]*vec
            dd=joint.query(feature/scale)[0]
            mask &= (dd<=limit)&((feature[:,6:10]>=bounds[0])&(feature[:,6:10]<=bounds[1])).all(1)
            ds.append(dd)
        masks.append(mask); distances.append(np.maximum(*ds))
    gains=[]; states=[]; rolls=[]; probes=[]; checks=[]; comparisons=[]
    for row in models.itertuples():
        a=Adapter(row)
        ref=a.net(hist[:4],commands[:4],hist[:4,-1,:6])[:,1:]
        delta=(a.rollout(hist[:4],commands[:4])-ref).abs().max().item()
        assert delta<=2e-6
        replay=TREES/'periodic-dynamics-architecture-comparison-v6/experiments/periodic_architecture_v6/cache/development_replay_b9_6ctti'
        pd.testing.assert_frame_equal(va,pd.read_parquet(replay/'native/validation/windows.parquet'))
        pred_dir=replay/'predictions' if row.architecture!='transformer' else TREES/'periodic-dynamics-architecture-comparison-v10/experiments/periodic_architecture_v7/results/development/supplement/predictions'
        archive=np.load(pred_dir/(row.id+'.npy'),mmap_mode='r')[ix[:4],1:]
        np.testing.assert_allclose(ref.numpy(),archive,atol=1e-4,rtol=1e-5)
        checks.append((row.id,delta,abs(ref.numpy()-archive).max()))
        p=a.rollout(hist,torch.cat([commands,commands[:,-1:].expand(-1,100,-1)],1)).numpy()
        state_ood=state_tree.query((p/scale[:6]).reshape(-1,6))[0].reshape(p.shape[:2])>state_limit
        for k,n in enumerate(steps+[200]):
            y=p[:,n-1]
            finite=np.isfinite(p[:,:n]).all((1,2))
            outside=((y<state_bounds[0])|(y>state_bounds[1])).any(1)
            yp=y.copy()
            if n<=100:
                for j in range(2):
                    pos=np.nan_to_num(times[:,k,j]).clip(0,100)
                    l=np.floor(pos).astype(int)
                    sl=slice(j*3,j*3+3)
                    rows=np.arange(len(ix))
                    left=np.where((l==0)[:,None],hist[:,-1,sl].numpy(),p[rows,np.maximum(l-1,0),sl])
                    yp[:,sl]=left+(p[rows,np.minimum(l,99),sl]-left)*(pos-l)[:,None]
                err=np.sqrt(avg((yp-target[:,k])**2,flights))
                hold=np.sqrt(avg((hist[:,-1,:6].numpy()-target[:,k])**2,flights))
            else: err=hold=np.full(6,np.nan)
            rolls.append([row.id,20*n,finite.mean(),avg(outside,flights)[0],avg(state_ood[:,n-1],flights)[0],avg(state_ood[:,:n].any(1),flights)[0],*err,*hold])
        states.append(a.rollout(hist,constant).numpy())
        member=[]
        for c,vec in enumerate(DIR):
            plus,minus=a.paired(hist,constant,torch.tensor(vec*eps[c],dtype=torch.float32))
            g=((plus-minus)/(2*eps[c])).numpy()
            member.append(g)
            m=masks[c]
            for k in range(25):
                probes.append([row.id,CH[c],20*(k+1),m.sum(),len(set(flights[m])),eps[c],*avg(g[m,k],flights[m]),*avg(g[m,k]>0,flights[m])])
        gains.append(member)
        if len(pairs):
            sel=np.unique(pairs[['i','j']].values)
            pred=a.rollout(torch.tensor(h[sel]),torch.tensor(u[sel,:10])).numpy()-h[sel,-1:,:6]
            for rec in pairs.itertuples():
                model=pred[np.searchsorted(sel,rec.i),rec.step-1]-pred[np.searchsorted(sel,rec.j),rec.step-1]
                comparisons.append([row.id,CH[rec.c],20*rec.step,rec.i,rec.j,rec.dose,*model,*[getattr(rec,axis) for axis in AX]])
    pd.DataFrame(comparisons,columns=['id','channel','ms','i','j','dose',*AX,*['observed_'+x for x in AX]]).to_csv(OUT/'observational_contrasts.csv',index=False)
    pd.DataFrame(checks,columns=['id','max_abs','archive_max_abs']).to_csv(OUT/'equivalence.csv',index=False)
    pd.DataFrame(rolls,columns=['id','ms','finite','outside_marginal','outside_joint_state','ever_outside_joint_state',*AX,*['hold_'+x for x in AX]]).to_csv(OUT/'rollout.csv',index=False)
    pd.DataFrame(probes,columns=['id','channel','ms','origins','flights','epsilon',*AX,*['positive_'+x for x in AX]]).to_csv(OUT/'gains.csv',index=False)
    g=np.array(gains); y=np.array(states); uq=[]
    for c in range(4):
        m=masks[c]
        for k in [4,9]:
            for group,idx in [('gru',slice(0,3)),('tcn',slice(3,6)),('transformer',slice(6,9)),('architecture',slice(None)),('all',slice(None))]:
                state=y[idx][:,m,k,:]/scale[:6]
                response=g[idx,c][:,m,k,:]*eps[c]/scale[:6]
                if group=='architecture':
                    state=state.reshape(3,3,-1,6).mean(1); response=response.reshape(3,3,-1,6).mean(1)
                s=np.sqrt((state.std(0,ddof=1)**2).mean(1))
                r=np.sqrt((response.std(0,ddof=1)**2).mean(1))
                agreement=(response.min(0)*response.max(0)>0)
                low=s<=np.quantile(s,.25)
                high=r>=np.quantile(r,.75)
                for fl in sorted(set(flights[m])):
                    mask=flights[m]==fl
                    uq.append([CH[c],(k+1)*20,group,fl,mask.sum(),s[mask].mean(),r[mask].mean(),int((low&mask).sum()),int((low&high&mask).sum()),np.mean(np.array(distances[c])[m][mask]),*agreement[mask].mean(0)])
    pd.DataFrame(uq,columns=['channel','ms','group','flight','n','state_sd','response_sd','low_state_n','low_state_high_response_n','distance',*AX]).to_csv(OUT/'disagreement.csv',index=False)
    print('joint threshold',limit,'windows',len(ix),'state threshold',state_limit,'matches',counts.to_dict(),flush=True)
if __name__=='__main__': main()
