"""History and matching. Basis and history adapted from 2A match.py."""
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from assets import A, cache, local, table

def B(p):
    return np.stack([np.cos(p), np.sin(p), np.cos(2 * p), np.sin(2 * p)], -1)


def design(t, p):
    return np.concatenate([np.stack([np.ones_like(p), t + np.zeros_like(p)], -1), B(p)], -1)


def fit(y, p, end):
    s = slice(end - 16, end)
    A = design(np.linspace(-0.5, 0.5, 16), p[:, s])
    c = np.linalg.pinv(A) @ y[:, s]
    cond = np.linalg.cond(A)
    rms = np.sqrt(np.mean((A @ c - y[:, s]) ** 2, 1))
    ok = (np.linalg.matrix_rank(A) == 6) & (cond < 100)
    return c[:, 0], c[:, 2:, 5:7], ok, cond, rms


def history(d, y, u, ph, age):
    p = ph[:, :26, 0]
    inc = np.diff(np.unwrap(p))
    valid = (
        ((inc > 0) & (inc < np.pi)).all(1)
        & (ph[:, :26, 1] > 0).all(1)
        & ((age[:, :26] >= 0) & (age[:, :26] <= 0.06)).all(1)
    )
    assert np.isfinite(y[:, :26]).all() and np.isfinite(u[:, :26]).all() and np.isfinite(p).all()
    b, a, ok, cond, rms = fit(y, p, 24)
    chosen = np.zeros(len(d), bool)
    for _, g in d[ok & valid].sort_values("t_us").groupby("flight"):
        last = -np.inf
        for j, t in g.t_us.items():
            if t - last > 1500000:
                chosen[j] = True
                last = t
    x = np.c_[ph[:, 25], b, u[:, 10:26].mean(1)]
    return (
        chosen,
        x,
        a,
        dict(
            grid_history=valid,
            fit_history=valid & ok,
            selected=chosen,
            cond=cond,
            rms_p=rms[:, 5],
            rms_q=rms[:, 6],
        ),
    )


groups = np.array([1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3])

def phase(o,u,c):
    t,h=o.T
    out=[]
    for k in range(50):
        j=26+k-int(c['delay'])
        assert 0<=j<=26+k
        hz=h*c['p']+(1-c['p'])*(c['bias']+c['gain']*u[:,j,2])
        t=t+.02*np.pi*(h+hz)
        out.append(t)
        h=hz
    return np.stack(out,1)

def match(d,x,r,i):
    day,fl,t=d.date.values,d.flight.values,d.t_us.values
    assert not set(day[r])&set(day[i]) and not set(fl[r])&set(fl[i])
    scale=np.maximum(x[r].std(0),1e-6)
    scale[0]=np.pi
    z=x/(scale*np.sqrt(groups))
    def dist(l,j):
        dp=abs(x[l,0,None]-x[j,0])
        return np.sqrt(cdist(z[l,1:],z[j,1:],'sqeuclidean')+(np.minimum(dp,2*np.pi-dp)/np.pi)**2)
    def cross(j):
        return (day[j,None]==day[j]) & (fl[j,None]!=fl[j])
    mins=[]
    for date in np.unique(day[r]):
        j=r[day[r]==date]
        mins.extend(np.where(cross(j),dist(j,j),np.inf).min(1))
    cap=np.quantile(mins,.95)
    assert np.isfinite(cap)
    er=dist(i,r)
    cols=[]
    for flight in np.unique(fl[r]):
        j=np.flatnonzero(fl[r]==flight)
        cols.append(j[er[:,j].argmin(1)])
    near=np.sort(np.stack(cols,1),1)
    row=np.arange(len(i))[:,None]
    nn=r[near[row,np.argsort(er[row,near],axis=1,kind='stable')[:,:12]]]
    assert all(len(set(v))==12 for v in fl[nn])
    ee=dist(i,i)
    result=dict(nn=nn)
    for tag,mask in zip('XL',[cross(i),(fl[i,None]==fl[i])&(t[i,None]-t[i]>=5000000)]):
        m=np.where(mask,ee,np.inf)
        j=m.argmin(1)
        dd=m.min(1)
        ok=dd<=cap
        assert mask[np.flatnonzero(ok),j[ok]].all()
        result.update({tag:i[j],tag+'ok':ok,tag+'dist':dd})
    # Direct scalar-group metric and first unique flight scan on a subset.
    for pos in [0,len(i)//2,len(i)-1]:
        l=i[pos]
        delta=abs(x-x[l])
        delta[:,0]=np.minimum(delta[:,0],2*np.pi-delta[:,0])
        ds=np.sqrt(sum(((delta[:,s]/scale[s])**2).mean(1) for s in
                       [slice(0,1),slice(1,2),slice(2,4),slice(4,7),slice(7,10),slice(10,13)]))
        ordered=r[np.argsort(ds[r],kind='stable')]
        expect=ordered[~pd.Index(fl[ordered]).duplicated()][:12]
        np.testing.assert_array_equal(expect,nn[pos])
        for tag,eligible in [('X',(day==day[l])&(fl!=fl[l])),('L',(fl==fl[l])&(t<=t[l]-5000000))]:
            pool=i[eligible[i]]
            if len(pool):
                j=pool[np.argmin(ds[pool])]
                assert result[tag][pos]==j and result[tag+'ok'][pos]==(ds[j]<=cap)
            else:
                assert not result[tag+'ok'][pos]
    return result,cap,scale

def main():
    data=np.load(local/'verified.npz')
    raw=pd.read_csv(local/'roster.csv')
    y,u,ph,age=[data[k] for k in ('y','u','ph','age')]
    sel,x,a,info=history(raw,y[:,:26],u[:,:26],ph[:,:26],age[:,:26])
    hist=pd.read_csv(cache/'history.csv')
    old=dict(np.load(cache/'locked.npz'))
    for k,v in info.items():
        np.testing.assert_allclose(hist[k],v,rtol=1e-10,atol=1e-10)
    x,a,u=x[sel],a[sel],u[sel]
    for k,v in dict(sel=sel,x=x,a=a).items():
        np.testing.assert_allclose(old[k],v,atol=1e-10,rtol=0)
    d=raw[sel].reset_index(drop=True)
    assert d.sort_values('t_us').groupby('flight').t_us.diff().min()>1500000
    assert d.groupby('fold').size().tolist()==[848,984,2250]
    d.to_csv(local/'d.csv',index=False)
    np.savez(local/'inputs.npz',x=x,a=a,u=u,sel=sel)
    records=[]
    for f,c in enumerate(json.loads((local/'clock.json').read_text())):
        ev=d.fold.values==f
        fit=np.unique(d.date[~ev])
        out={}
        for date in ['outer',*fit]:
            r=np.flatnonzero(~ev & (d.date.values!=date))
            i=np.flatnonzero(ev if date=='outer' else d.date.values==date)
            assert d.date.iloc[r].nunique()==(8 if date=='outer' else 7)
            z,cap,scale=match(d,x,r,i)
            if date=='outer':
                np.testing.assert_allclose(table(A,'limits').iloc[f,3:].values,[cap,*scale],atol=1e-10,rtol=0)
                for k,v in z.items():
                    np.testing.assert_allclose(v,old[k][i],atol=1e-10,rtol=0)
            both=z['Xok']&z['Lok']
            records.append([f,date,len(r),len(i),z['Xok'].sum(),both.sum(),cap,*scale])
            for k,v in z.items():
                if k not in out:
                    out[k]=np.empty((len(d),*v.shape[1:]),dtype=v.dtype)
                out[k][i]=v
        assert (ev[out['nn']]==False).all()
        assert (d.date.values[out['nn']]!=d.date.values[:,None]).all()
        np.savez(local/f'matches{f}.npz',**out)
        sample=np.flatnonzero(ev)[::80]
        th=phase(x[sample,:2],u[sample],c)
        for k in range(50):
            alt=u[sample].copy()
            alt[:,27+k:]=np.nan
            np.testing.assert_array_equal(th[:,:k+1],phase(x[sample,:2],alt,c)[:,:k+1])
        print('fold',f,'outer and 8 inner matches, prefix OK',flush=True)
    pd.DataFrame(records,columns=['fold','target','library','TS','TSX','TSXL','cap',*table(A,'limits').columns[4:]]).to_csv('libraries.csv',index=False)
    cov=raw.groupby(['fold','date','flight']).size().rename('raw').to_frame()
    sub=d.assign(TS=1,TSX=old['Xok'],TSXL=old['Xok']&old['Lok'])
    cov=cov.join(sub.groupby(['fold','date','flight'])[['TS','TSX','TSXL']].sum()).reset_index()
    assert cov[['TS','TSX','TSXL']].sum().tolist()==[4082,3876,2699]
    ref=table(A,'coverage')
    for df in (cov,ref):
        df.sort_values(['fold','date','raw','TS','TSX','TSXL'],inplace=True)
    cols=['fold','date','raw','TS','TSX','TSXL']
    pd.testing.assert_frame_equal(cov[cols].reset_index(drop=True),ref[cols].reset_index(drop=True))
    cov.to_csv('coverage.csv',index=False)

if __name__=='__main__':
    main()
