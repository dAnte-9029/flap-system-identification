"""Single foreground batch. Run from repository root with project Python."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[key]='1'
import sys,time,json,multiprocessing as mp
from hashlib import sha256
import numpy as np
import pandas as pd
import scipy
from importlib.metadata import version
from assets import here,local,config,audit
from model import axes,channels,core,weights,matrices,predict,history,donors
from checks import synthetic,prefix,independent

def one(task):
    f,k=task
    records=[]
    for case,blocks in matrices(y[:,:26],u,ph[:,:26],clocks[f],k,coef,short,old):
        sub=np.flatnonzero(old>=0) if case=='old' else np.arange(len(m))
        meta=m.iloc[sub]
        ev=meta.fold.values==f
        i,j=np.flatnonzero(~ev),np.flatnonzero(ev)
        assert meta.iloc[i].date.nunique()==8 and meta.iloc[j].date.nunique()==4
        assert not set(meta.iloc[i].flight)&set(meta.iloc[j].flight)
        assert not set(meta.iloc[i].date)&set(meta.iloc[j].date)
        w=weights(meta.iloc[i])
        for arm,x in blocks.items():
            cols=slice(5,7) if case=='old' or arm=='inphase' else slice(2,8)
            # Only gather training labels. No evaluation labels in either solver.
            origin=y[sub,25,cols]
            target=y[sub[i],26+k,cols]-origin[i]
            for method in (['ridge','rbf'] if case in ['main','old'] else ['ridge']):
                lam=config[case if case in ('weak','strong') else method]
                pred=predict(x,i,j,w,target,method,lam)
                check=0.
                if (f,k,case,arm,method)==(0,0,'main','BLH','ridge'):
                    check=independent(x,i,j,w,target,pred)
                    assert check<=1e-8
                assert np.isfinite(pred).all()
                records.append((method,case,arm,sub[j],pred+origin[j],len(i),x.shape[1],check))
    return f,k,records

def quality():
    rows=[]
    out=[]
    for name in ['history','short']:
        window=config[name]
        c,r,cond,rms,cov=history(y[:,:26],ph[:,:26],window)
        v=y[:,slice(*window)]
        bad=cond>100
        np.savez(local/(name+'.npz'),coef=c,rank=r,cond=cond,rms=rms,cycles=cov)
        for axis,values,res in zip(channels,v.transpose(2,0,1),rms.T):
            rows.append([name,axis,r.min(),(r<6).sum(),np.median(cond),cond.max(),bad.mean(),
                         cov.min(),np.median(cov),cov.max(),values.min(),values.max(),
                         (np.diff(values)==0).mean(),np.sqrt(np.mean(res**2)),res.max(),
                         np.mean(res**2*bad)])
        out.append(c)
    pd.DataFrame(rows,columns=('window axis min_rank deficient median_cond max_cond above100 '
        'min_cycles median_cycles max_cycles min max repeated rms worst_rms bad_mse').split()).to_csv(here/'quality.csv',index=False)
    return out

def launch():
    global m,y,u,ph,clocks,coef,short,old
    start=time.monotonic()
    assert __debug__ and not os.getenv('CUDA_VISIBLE_DEVICES')
    for line in (here/'plan.sha256').read_text().splitlines():
        digest,name=line.split()
        assert sha256((here/name).read_bytes()).hexdigest()==digest
    local.mkdir(mode=0o700)
    versions=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,
                  pandas=pd.__version__,matplotlib=version("matplotlib"))
    assert versions==config['versions']
    checks=synthetic()
    m,y,u,ph,clocks=audit()
    for f,c in enumerate(clocks):
        j=np.flatnonzero(m.fold.values==f)[:5]
        prefix(y[j],u[j],ph[j],c)
        assert int(c['delay'])==config['delay'][f]
        assert sorted(pd.to_datetime(m.date[m.fold==f]).dt.day.unique())==config['days'][f]
    coef,short=quality()
    old=donors(m,y[:,:26],u[:,:27],ph[:,:26])
    print('identity, grids, clocks, support, prefix checks passed',flush=True)
    predictions={}
    counts=[]
    tasks=[(f,k) for f in range(3) for k in range(50)]
    seen=set()
    with mp.get_context('fork').Pool(config['workers']) as pool:
        for f,k,records in pool.imap_unordered(one,tasks):
            assert (f,k) not in seen
            seen.add((f,k))
            for method,case,arm,j,p,n,width,gap in records:
                key=method+'_'+case+'_'+arm
                if key not in predictions:
                    predictions[key]=np.full((len(m),50,p.shape[1]),np.nan)
                arr=predictions[key]
                assert np.isnan(arr[j,k]).all() and (m.fold.values[j]==f).all()
                arr[j,k]=p
                counts.append([method,case,arm,f,k,n,len(j),width])
                checks['independent_ridge']=max(checks.get('independent_ridge',0),gap)
            if len(seen)%50==0:
                print('fold-step tasks',len(seen),flush=True)
    expected={'main':config['main'],'short':core[1:],'held':core,'form':['static','inphase'],
              'weak':core,'strong':core}
    if old is not None:
        expected['old']=config['old']
    assert set(predictions)=={f'{e}_{s}_{a}' for s,arms in expected.items() for a in arms
                             for e in (['ridge','rbf'] if s in ['main','old'] else ['ridge'])}
    for key,arr in predictions.items():
        mask=old>=0 if '_old_' in key else np.ones(len(m),bool)
        assert np.isfinite(arr[mask]).all() and np.isnan(arr[~mask]).all()
    counts=pd.DataFrame(counts,columns='method case arm fold k train evaluation columns'.split())
    assert len(counts)==150*len(predictions)
    counts.groupby(['method','case','arm','fold']).agg(steps=('k','size'),fit=('train','first'),
        evaluation=('evaluation','first'),min_dim=('columns','min'),max_dim=('columns','max')).to_csv(here/'counts.csv')
    np.savez(local/'locked.npz',**predictions)
    del predictions
    locked=time.monotonic()
    print('predictions locked',flush=True)
    from score import score
    score(m,y,ph,checks)
    assert np.isfinite(list(checks.values())).all() and max(checks.values())<=1e-8
    pd.Series(checks,name='max_abs').rename_axis('check').to_csv(here/'checks.csv')
    (here/'runtime.json').write_text(json.dumps(dict(versions=versions,workers=config['workers'],
        threads_per_worker=1,models=len(counts),tasks=len(seen),lock_seconds=locked-start,
        seconds=time.monotonic()-start),indent=2)+'\n')

if __name__=='__main__':
    launch()
