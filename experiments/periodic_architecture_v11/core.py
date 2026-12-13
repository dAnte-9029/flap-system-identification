"""Common contracts. Data arrays for inference statistics are flight x fixed seed."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RES=HERE/'results'
CACHE=HERE/'cache'
CFG=yaml.safe_load((HERE/'research.yaml').read_text())
POPS=CFG['populations']
MODELS,SEEDS,AXES=[CFG[k] for k in ('models','seeds','axes')]
R=['gru','lstm']
LEADS=CFG['E11']['compared']
V6,V7,V8,V9=[HERE.parent/f'periodic_architecture_v{i}' for i in (6,7,8,9)]
KEY=['flight','seed','model','axis']
TOL=CFG['tolerance']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def dump(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')


def aligned(df,keys,expected):
    idx=pd.MultiIndex.from_tuples(list(expected),names=keys)
    assert idx.is_unique and not df.duplicated(keys).any()
    out=df.set_index(keys)
    if len(keys)==1:
        out.index=pd.MultiIndex.from_arrays([out.index],names=keys)
    assert len(out)==len(idx) and idx.isin(out.index).all(),keys
    return out.reindex(idx)


def nodes(t,t0):
    lo,hi=t.searchsorted([t0,t0+2],'right')
    assert 0<lo<hi<len(t) and t[0]<=t0 and t[-1]>=t0+2
    pos=((t[lo:hi]-t0)*50).clip(0,100)
    ix=np.ceil(pos).astype(int).clip(1,100)-1
    return slice(lo,hi),ix,pos-ix


def interpolate(path,ix,a,reference=None):
    left=(path if reference is None else reference)[ix]
    return left+(path[ix+1]-left)*a[:,None]


def modify(raw,avg,j,dose,shift):
    old=raw[:,:20,j].astype(float)
    slow=avg[:,:20,j].astype(float)
    proxy=slow if j<2 else old-slow
    r=proxy-proxy.mean(1,keepdims=True)
    roll=np.roll(r,shift,axis=1)
    norm=np.linalg.norm(r,axis=1)
    y=raw.copy()
    y[:,:20,j]=old-dose*roll
    delta=old-y[:,:20,j]
    err=abs(np.linalg.norm(delta,axis=1)-dose*norm)
    assert np.max(abs(delta.mean(1)))<2e-6 and err.max()<1e-5
    assert np.array_equal(y[:,-1],raw[:,-1])
    assert np.array_equal(y[:,:,np.arange(16)!=j],raw[:,:,np.arange(16)!=j])
    assert np.array_equal(y[norm==0],raw[norm==0])
    def jumps(h):
        diff=np.diff(h[:,:,j].astype(float),axis=1)
        return abs(diff[:,-1]),np.sqrt(np.mean(diff**2,1))
    base,fd=jumps(raw)
    end,fd1=jumps(y)
    return y,dict(norm=norm,mean_error=abs(delta.mean(1)),norm_error=err,
                  corr=np.divide((r*roll).sum(1),norm**2,out=np.full(len(r),np.nan),where=norm>0),
                  jump0=base,jump=end,fd0=fd,fd=fd1)


def feedback(ll,al,la,aa):
    # State first, then memory. Reverse path replaces memory first.
    return dict(current=((al-ll)+(aa-la))/2,memory=((la-ll)+(aa-al))/2,
                interaction=aa-al-la+ll,current_first=al-ll,memory_last=aa-al,
                current_last=aa-la,memory_first=la-ll)


def integrate(d,x):
    return np.concatenate([x[:,:1],x[:,:1]+d.cumsum(1)],axis=1)


def node_terms(d,x):
    s=integrate(d,x)
    b=d-np.diff(x,axis=1)
    diag=(b*b).cumsum(1)
    cross=b.cumsum(1)**2-diag
    sq=(s[:,1:]-x[:,1:])**2
    return s,dict(sq=sq,diagonal=diag,cross=cross),abs(sq-diag-cross).max()


def intervals(arr,primary=None):
    """[contrast, flight, seed]. Same ordered roster and bootstrap draws in all calls."""
    assert np.isfinite(arr).all() and arr.shape[2]==3
    x=arr.mean(2)
    n=x.shape[1]
    cfg=CFG['bootstrap']
    draws=np.random.default_rng(cfg['seed']).integers(n,size=(cfg['draws'],n))
    weights=np.array([np.bincount(d,minlength=n) for d in draws])/n
    point=x.mean(1)
    boot=x@weights.T
    lo,hi=np.quantile(boot,[.025,.975],axis=1)
    loo=(x.sum(1,keepdims=True)-x)/(n-1)
    sd=boot.std(1,ddof=1)
    zero=(np.ptp(x,axis=1)==0)|(sd==0)
    sd[zero]=0
    out=pd.DataFrame(dict(estimate=point,lo=lo,hi=hi,n=n,same=(x*point[:,None]>0).sum(1),
                          loo_min=loo.min(1),loo_max=loo.max(1),zero_sd=zero,sd=sd))
    for j,seed in enumerate(SEEDS):
        out[f'seed{seed}']=arr[:,:,j].mean(1)
    if primary is not None:
        use=np.asarray(primary,dtype=bool)
        good=use&~zero
        c=np.quantile(np.max(abs((boot[good]-point[good,None])/sd[good,None]),0),.95) if good.any() else 0
        out['primary']=use
        out.loc[use,'critical']=c
        for k,s in [('sim_lo',-1),('sim_hi',1)]:
            out.loc[use,k]=(point+s*c*sd)[use]
    return out


class Tests:
    def __init__(self):
        self.keys=[]
        self.arr=[]

    def add(self,x,**keys):
        self.keys.append(keys)
        self.arr.append(x)

    def table(self,size=0):
        keys=pd.DataFrame(self.keys)
        mask=keys.pop('primary').to_numpy() if size else None
        if size:
            assert mask.sum()==size
        return pd.concat([keys,intervals(np.stack(self.arr),mask)],axis=1)


def pairs(axis):
    for m,k in itertools.combinations(MODELS,2):
        if axis in ('vN','vE') and m=='mlp' and k in R:
            yield k,m
        else:
            yield m,k
