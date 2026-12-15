"""Explicit whole-flight indices and direct native quadrature, without V12 stats or projectors."""
from pathlib import Path
import json,itertools
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
CACHE=ROOT/'cache/development'
AX=['vN','vE','vD','q']
NET=['tcn','transformer']
REC=['gru','lstm']

def definitions(early):
    for a in AX:
        for n in NET:
            for b in (['mlp'] if a in AX[:2] else REC):
                yield 'F15',n,'Full',b,'MLP' if b=='mlp' else 'RU',a
            if early:continue
            for v in ['PoolH','PoolBoth','PoolR']:
                yield 'F16',n,v,n,'Full',a
            yield 'F16I',n,'PoolBoth',n,'Full',a
        if early:continue
        for n in REC:
            for b in ['Mean','RU','Current']:
                yield 'F17',n,'Separate',n,b,a
            if a in AX[2:]:yield 'F17P',n,'Separate',n,'RU',a

def bootstrap(early=False,stage16=False,stage17=False):
    df=pd.read_parquet(OUT/('e15.parquet' if early else 'flight_seed.parquet'))
    idx=['network','variant','axis','flight','seed']
    assert not df.duplicated(idx).any()
    keys=['family','network','variant','base','reference','axis']
    matrix=list(definitions(early))
    if stage16:matrix=[r for r in matrix if r[0] in ['F16','F16I']]
    if stage17:matrix=[r for r in matrix if r[0] in ['F17','F17P']]
    fl=sorted(df.flight.unique())
    assert len(fl)==27
    ix=np.random.default_rng(17).integers(0,27,(10000,27))
    memo={}
    def fetch(n,v,a):
        key=(n,v,a)
        if key not in memo:
            part=df[(df.network==n)&(df.axis==a)&(df.variant==v)]
            arr=part.pivot(index='flight',columns='seed',values='slow' if a in AX[:2] else 'fixed').loc[fl,[17,29,43]].values
            assert np.isfinite(arr).all()
            memo[key]=np.vstack([arr.mean(0),arr[ix].mean(1),arr.mean(0)[:,None].repeat(3,1)])
        return memo[key]
    series=[]
    for f,n,v,b,r,a in matrix:
        x,y=fetch(n,v,a),fetch(b,r,a)
        if f=='F17P':z=100*(np.sqrt(x).mean(1)/np.sqrt(y).mean(1)-1)
        elif f=='F16I':z=(x+y-fetch(n,'PoolH',a)-fetch(n,'PoolR',a)).mean(1)
        else:z=x.mean(1)-y.mean(1)
        series.append(z)
    d=pd.DataFrame(matrix,columns=keys)
    z=np.array(series)
    d['estimate']=z[:,0]
    boot=z[:,1:-3]
    d['lo'],d['hi']=np.percentile(boot,[2.5,97.5],axis=1)
    d[['seed17','seed29','seed43']]=z[:,-3:]
    for family,i in d.groupby('family').indices.items():
        sd=np.std(boot[i],axis=1,ddof=1)
        assert (sd>0).all()
        width=np.percentile(np.max(abs(boot[i]-z[i,:1])/sd[:,None],axis=0),95)*sd
        d.loc[i,'sim_lo']=z[i,0]-width
        d.loc[i,'sim_hi']=z[i,0]+width
    expected=d.set_index(keys,verify_integrity=True)
    answer=pd.read_csv(OUT/('e15.csv' if early else 'hypotheses.csv'))
    if stage16:answer=answer[answer.family.isin(['F16','F16I'])]
    if stage17:answer=answer[answer.family.isin(['F17','F17P'])]
    answer=answer[answer.family.str.startswith('F')].set_index(keys,verify_integrity=True)
    assert len(answer)==len(expected)
    err=np.abs(expected.values-answer.loc[expected.index,expected.columns].values).max()
    assert err<=1e-10,err
    return float(err)

def sample(label,paths,native):
    # Sample first window of each flight. All members on both clocks.
    win=pd.read_parquet(OUT/'development/windows.parquet')
    screen=pd.read_parquet(ROOT.parent/'periodic_architecture_v9/e7/development/screen.parquet')
    screen=screen[(screen.max_order>=3)&screen.window_has_two_order3]
    official=np.load(CACHE/(label+'_scores.npy'),mmap_mode='r')
    worst=0.
    for r in win.drop_duplicates('flight').itertuples():
        with np.load(native/(r.trace+'.npz')) as z:
            for j,ch in enumerate('vw'):
                clock=z['t'+ch]
                start=r.decision_us*1e-6
                ix=np.flatnonzero((clock>start)&(clock<=start+2))
                t=clock[ix]
                x=z['raw'+ch][ix].astype(float)
                left=z['left'+ch][ix]
                phi=z['phi'+ch][ix]
                pos=(t-start)*50
                k=np.minimum(pos.astype(int),99)
                part=paths[r.Index,:,:,3*j:3*j+3]
                delta=part[k]+(part[k+1]-part[k])*(pos-k)[:,None,None]-x[:,None]
                # The error prefix is identically zero. Integrate piecewise linear error.
                e=np.vstack([np.zeros((1,delta.shape[1]*3)),delta.reshape(len(ix),-1)])
                times=np.r_[clock[ix[0]-1],t]
                slow=[]
                for i,l in enumerate(left):
                    a=max(l,times[0])
                    begin=times.searchsorted(a,'right')
                    u=(a-times[begin-1])/(times[begin]-times[begin-1])
                    v=e[begin-1]*(1-u)+e[begin]*u
                    area=np.trapz(np.vstack([v,e[begin:i+2]]),np.r_[a,times[begin:i+2]],axis=0)
                    slow.append(area/(t[i]-l))
                slow=np.array(slow)
                fast=e[1:]-slow
                def project(ii,order):
                    X=np.column_stack([fn(phi[ii]*h) for h in range(1,order+1) for fn in (np.cos,np.sin)])
                    return X@np.linalg.lstsq(X,fast[ii],rcond=None)[0]
                groups=screen[(screen.window==r.window)&(screen.channel==ch)]
                beats=[np.flatnonzero(np.floor(phi/(2*np.pi))==c) for c in groups.cycle]
                use=np.concatenate(beats)
                fixed=project(use,3)
                local=np.vstack([project(b,3) for b in beats])
                high=np.vstack([project(b,h) for b,h in zip(beats,groups.max_order)])
                terms=[slow[use],fixed,local-fixed,high-local,fast[use]-high]
                products=[e[1:]**2,e[1:][use]**2]+[v*v for v in terms]+[2*v*w for v,w in itertools.combinations(terms,2)]
                scores=np.stack([p.mean(0).reshape(-1,3).T for p in products],-1)
                err=abs(scores-official[r.Index,3*j:3*j+3]).max()
                assert err<=1e-10,err
                worst=max(worst,err)
    return float(worst)
