"""Flight-paired local diagnostics and measured-phase projections."""
import numpy as np
import pandas as pd
import torch
from analyze_v21 import AXES,OUT,V20,args,arrays,get_pred,load,support,tag,v16
from mechanism_v21 import Mechanism

def decomposition(arm,seed):
    split,frame=support(None)
    model=load(arm,seed,None)
    net=Mechanism(arm,seed).eval()
    net.load_state_dict(model.net.state_dict())
    ins=arrays(split)
    records=[]
    with torch.no_grad():
        for (day,flight),ii in frame.groupby(['date','flight']).indices.items():
            cs=[];es=[];skips=[]
            for ids in np.array_split(frame.index.to_numpy()[ii],1+len(ii)//256):
                h,t=model.encode_inputs(*args(ins,ids))
                base,c,raw=net.parts(h,t)
                cs.append((c*model.ys).numpy())
                es.append(ins[0][ids,26:36]-(base[:,:10]*model.ys+model.ym).numpy())
                skips.append(((base-raw)*model.ys).numpy())
            c,e,s=map(np.concatenate,(cs,es,skips))
            for k in range(50):
                for i,axis in enumerate(AXES):
                    corr=c[:,k,i] if k<10 else c[:,-1,i]*([.896,.648,.352,.104][k-10] if k<14 else 0)
                    cosine=(corr@e[:,k,i])/(np.linalg.norm(corr)*np.linalg.norm(e[:,k,i])+1e-20) if k<10 else np.nan
                    records.append((arm,seed,day,flight,20*(k+1),axis,np.sqrt(np.mean(s[:,k,i]**2)),np.sqrt(np.mean(corr**2)),cosine))
    return pd.DataFrame(records,columns='arm seed date flight lead axis skip_rms correction_rms residual_cosine'.split())

def sensitivity():
    _,frame=support(None)
    # One temporal median per flight, independent of prediction error.
    ids=[g.index[len(g)//2] for _,g in frame.groupby(['date','flight'])]
    ins=arrays('dev')
    model=load('GRU-ABC',17,None)
    net=Mechanism('GRU-ABC',17).eval()
    net.load_state_dict(model.net.state_dict())
    h,t=model.encode_inputs(*args(ins,ids))
    scale=torch.tensor(np.std(v16.array('train_head'),axis=(0,1)))
    scales=torch.ones(13); scales[8:10]=scale
    h.requires_grad_()
    p=net(h,t)
    rec=[]
    for k in range(50):
        for a,axis in enumerate(AXES):
            grad=torch.autograd.grad(p[:,k,a].sum(),h,retain_graph=True)[0]
            g=((grad*scales).square().sum(-1).mean(0)).sqrt().numpy()
            rec.extend((20*(k+1),axis,(j-25)*20,float(x)) for j,x in enumerate(g))
    pd.DataFrame(rec,columns=['lead','axis','lag','sensitivity']).to_csv(OUT/'tables/gradients.csv',index=False)
    rng=np.random.default_rng(17)
    noise=torch.tensor(rng.choice([-1.,1.],h.shape),dtype=h.dtype)*scales
    records=[]
    with torch.no_grad():
        for label,lo,hi in [('old',0,10),('middle',10,20),('recent',20,26)]:
            for amp in (.02,.1,.25):
                change=torch.zeros_like(h)
                change[:,lo:hi]=noise[:,lo:hi]*amp
                # Symmetric directional response in normalized output units per input SD.
                response=(net(h+change,t)-net(h-change,t))/(2*amp)
                arr=response.square().mean(0).sqrt().numpy()
                records.extend((label,amp,20*(k+1),axis,arr[k,a]) for k in range(50) for a,axis in enumerate(AXES))
    pd.DataFrame(records,columns='block amplitude lead axis response'.split()).to_csv(OUT/'tables/perturbations.csv',index=False)

def harmonics():
    rec=[]
    for fold in range(3):
        split,f=support(fold)
        witness=OUT/'tables'/f'held_phase_fold{fold}.npz'
        if not witness.exists():
            np.savez_compressed(witness,rows=f.index,phase=v16.grid_phase(f)[:,26:,0])
        with np.load(witness) as z:
            np.testing.assert_array_equal(z['rows'],f.index)
            phase=z['phase'].astype(float)
        design=np.stack([np.ones_like(phase),np.broadcast_to(np.linspace(-1,1,50),phase.shape),np.cos(phase),np.sin(phase),np.cos(2*phase),np.sin(2*phase)],-1)
        inv=np.linalg.pinv(design)
        obs=inv@v16.array('train_y')[f.index,26:,4:7]
        for seed in (17,23,42):
            for arm in ('GRU-AB','GRU-ABC'):
                delta=inv@get_pred(arm,seed,fold,f)[:,:,4:7]-obs
                for k,sl in [(1,slice(2,4)),(2,slice(4,6))]:
                    sig=np.square(design[:,:,sl]@obs[:,sl])
                    err=np.square(design[:,:,sl]@delta[:,sl])
                    for (day,flight),ii in f.groupby(['date','flight']).indices.items():
                        v,e=sig[ii].mean((0,1)),err[ii].mean((0,1))
                        rec.extend((fold,seed,day,flight,arm,k,axis,x,y,1-y/x) for axis,x,y in zip(['vD','p','q'],v,e))
    pd.DataFrame(rec,columns='fold seed date flight arm harmonic axis target_energy error_energy recovered'.split()).to_csv(OUT/'tables/held_harmonics.csv.gz',index=False)

if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    (OUT/'tables').mkdir(exist_ok=True)
    if 'sensitivity' in sys.argv: sensitivity()
    if 'harmonics' in sys.argv: harmonics()
    if 'heads' in sys.argv:
        arms=['GRU-ABC']+['GRU-ABC-'+v for v in ('nodense','ctxinit','ctxonly','cap')]
        pd.concat([decomposition(a,s) for a in arms for s in (17,23,42)]).to_parquet(OUT/'tables/path_contributions.parquet',index=False)
