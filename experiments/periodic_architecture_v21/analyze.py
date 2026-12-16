"""Frozen C1 error propagation. Run from this directory with flap-train-gpu."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
V8=OUT.parent/'periodic_architecture_v8'
sys.path.insert(0,str(V8))
from archives import members,population,predictions
from diagnostics import tapes,AXES
from native_scores import NativeScores

seeds=[17,29,43]
models=['tcn','transformer']
intervals={'early':slice(0,25),'late':slice(25,100),'full':slice(0,100)}
checks={}
def check(name,x,y,tol=1e-10):
    err=np.max(np.abs(x-y))
    assert err<tol,(name,err)
    checks[name]=max(checks.get(name,0),err)

def native_scores(scorer,p):
    # Same linear projection as NativeScores.score, also retain the tail alone.
    out=np.empty((len(p),3,6))
    for i,channels in scorer.groups.items():
        for j,(d,ch,lo,hi,ix,alpha,dec) in enumerate(channels):
            a=slice(3*j,3*j+3)
            left=p[i,ix,a]
            sq=(left+(p[i,ix+1,a]-left)*alpha[:,None]-d['raw'+ch][lo:hi])**2
            early=d['t'+ch][lo:hi]-dec<=.5+1e-10
            out[i,:,a]=[sq[early].mean(0),sq[~early].mean(0),sq.mean(0)]
    return out

def load(pop,n,w):
    ids,_,_,_,_,truth=tapes(pop)
    y=truth['raw'].astype(float)
    assert y.shape==(w,101,6) and ids.flight.nunique()==n
    scorer=NativeScores(ids,population(pop)[0])
    groups=list(ids.groupby('flight',sort=True).indices.values())
    def flights(x):
        return np.stack([x[g].mean(0) for g in groups])
    data={}
    ref=pd.read_csv(V8/f'{pop}_native_summary.csv')
    for r in members().query("model in @models and arm=='C1' and train_steps in [25,100]").itertuples():
        p=np.load(predictions(pop,r.extra)/(r.id+'.npy'))
        assert p.shape==y.shape
        e=p.astype(float)-y
        d=np.diff(p.astype(float),axis=1)-np.diff(y,axis=1)
        check('delta',d,np.diff(e,axis=1))
        m,a,b=map(flights,(e**2,d**2,2*e[:,:-1]*d))
        check('step',np.diff(m,axis=1),a+b)
        check('cumulative',m[:,1:],m[:,:1]+a.cumsum(1)+b.cumsum(1))
        native=flights(native_scores(scorer,p))
        local=pd.read_parquet(V8/'native'/pop/(r.id+'.parquet')).query("mode=='local' and readout=='native' and end==100").set_index('flight').sort_index()
        assert list(local.index)==sorted(ids.flight.unique())
        data[r.model,r.train_steps,r.seed]=(m,a,b,native,e,d,local[AXES].values)
    assert len(data)==12
    for model in models:
        for h in (25,100):
            for mode,end,k in [('autonomous',25,0),('autonomous',100,2),('local',100,2)]:
                old=ref.query("model==@model and train_steps==@h and arm=='C1' and mode==@mode and end==@end and readout=='native'")
                assert len(old)==1
                rows=[data[model,h,s] for s in seeds]
                val=np.mean([z[3][:,k] if mode=='autonomous' else z[-1] for z in rows],axis=(0,1))
                check('V8_'+mode,val,old[AXES].values[0])
    return data,flights

steps=[]
results=[]
def contrast(pop,model,period,metric,x,base=None):
    # x: horizon, seed, point + shared bootstrap draws, component
    means=x.mean(1)
    diff=means[1]-means[0]
    lo,hi=np.quantile(diff[1:],[.025,.975],axis=0)
    for j,axis in enumerate(AXES):
        results.append([pop,model,period,axis,metric,*means[:,0,j],diff[0,j],lo[j],hi[j],
                        *(x[1,:,0,j]-x[0,:,0,j]),diff[0,j]/base[j] if base is not None else None])

def e34(pop,data,W):
    for model in models:
        bins={key:[] for key in intervals}
        for h in (25,100):
            for s in seeds:
                m,a,b,native,_,_,local=data[model,h,s]
                for j,axis in enumerate(AXES):
                    for i,row in enumerate(np.stack([x.mean(0)[:,j] for x in (m[:,:-1],m[:,1:],a,b,a+b)],1)):
                        steps.append([pop,model,h,s,axis,i,*row])
                for k,(period,sl) in enumerate(intervals.items()):
                    terms=[x.cumsum(1)[:,sl].mean(1) for x in (a,b)]
                    mse=m[:,1:][:,sl].mean(1)
                    check('interval',mse,m[:,0]+sum(terms))
                    if sl.start==0:
                        for x,t in zip((a,b),terms):
                            check('weighted',t,np.einsum('fti,t->fi',x[:,sl],np.arange(sl.stop,0,-1)/sl.stop))
                    vals=[mse,*terms,m[:,0],native[:,k]]
                    if period=='full':vals.append(local)
                    bins[period].append([W@v for v in vals])
        for period,values in bins.items():
            arr=np.array(values).reshape(2,3,-1,len(W),6)
            for i,key in enumerate(['MSE','A','B','MSE0','native','local'][:arr.shape[2]]):
                contrast(pop,model,period,key,arr[:,:,i],arr[0,:,0,0].mean(0) if i<4 else None)

def save(name):
    df=pd.DataFrame(results,columns='population model period axis metric short long delta lo hi seed17 seed29 seed43 delta_over_short_node_mse'.split())
    df.to_csv(OUT/name,index=False)
    results.clear()
    return df

# V17 analyze.samples resampling, sorted whole flights, fixed seeds.
cache={}
for pop,n,w in [('development',27,2851),('historical_holdout',28,3382)]:
    W=np.vstack([np.ones(n),np.random.default_rng(17).multinomial(n,np.full(n,1/n),2000)])/n
    data,flights=load(pop,n,w)
    e34(pop,data,W)
    cache[pop]=data,flights,W
    print(pop,checks,flush=True)
pd.DataFrame(steps,columns='population model train_steps seed axis i MSE_i MSE_next A B A_plus_B'.split()).to_csv(OUT/'steps.csv',index=False)
main=save('intervals.csv')

def e35(pop,data,flights,W):
    for model in models:
        for period,sl in intervals.items():
            values=[]
            for h in (25,100):
                for s in seeds:
                    m,a,b,_,e,d,_=data[model,h,s]
                    # Same weights as E34 for full, uniform within each subinterval.
                    weights=np.arange(100,0,-1)/100 if period=='full' else np.ones(sl.stop-sl.start)/(sl.stop-sl.start)
                    def moment(x):
                        return W@np.einsum('fti,t->fi',x[:,sl],weights)
                    scale=np.sqrt(moment(m[:,:-1])*moment(a))
                    assert np.all(scale>1e-12)
                    rho=moment(b)/(2*scale)
                    assert np.max(abs(rho))<=1+1e-12
                    row=[scale,rho]
                    if period!='full':
                        row.extend([moment(flights(e[:,:-1]*d<0)),moment(flights(abs(e[:,1:])<abs(e[:,:-1])))])
                    values.append(row)
            arr=np.array(values).reshape(2,3,-1,len(W),6)
            for i,key in enumerate(['scale','rho','opposite','shrink'][:arr.shape[2]]):
                contrast(pop,model,period,key,arr[:,:,i])
            if period=='full':
                scale,rho=arr[:,:,0],arr[:,:,1]
                # Midpoint product rule for 2*scale*rho, paired by seed.
                amp=2*scale*rho.mean(0)
                direction=2*rho*scale.mean(0)
                check('product',np.diff(amp+direction,axis=0),np.diff(2*scale*rho,axis=0))
                for key,z in [('amplitude',amp),('direction',direction)]:
                    contrast(pop,model,period,key,z)
for pop,args in cache.items():
    e35(pop,*args)
aux=save('interaction.csv')
check('B_split',main.query("period=='full' and metric=='B'").delta.values,
      sum(aux[aux.metric==k].delta.values for k in ['amplitude','direction']))
print(checks)
