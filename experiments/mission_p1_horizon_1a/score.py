"""Score only locked predictions. Beat convention adapted from 2A score.py."""
import numpy as np
import pandas as pd
from assets import local, A, H, table, cache
from construct import design
from fit import ms

def beat(phi,error,k):
    grid=np.arange(51)
    lo,hi=np.interp(np.array([k-1,k])*2*np.pi,phi,grid)
    if k==1:
        lo=1.
    t=np.r_[lo,grid[(grid>lo)&(grid<hi)],hi]
    assert len(t)>=7 and phi[-1]>=k*2*np.pi
    j=np.maximum(2,np.ceil(t).astype(int))
    frac=t-j+1
    p=phi[j-1]+frac*(phi[j]-phi[j-1])
    r=error[j-2]+frac[:,None,None]*(error[j-1]-error[j-2])
    wt=np.convolve(np.diff(t),[.5,.5])/(hi-lo)
    W=np.sqrt(wt[:,None])
    e=r.reshape(len(t),-1)*W
    X=design((t-lo)/(hi-lo)-.5,p)*W
    assert np.linalg.matrix_rank(X)==6 and np.linalg.cond(X)<100
    q=np.linalg.qr(X)[0]
    c=q.T@e
    parts=[e,c[:2],c[2:],e-q@c]
    return [x.reshape(-1,*error.shape[1:]) for x in parts]

def measures(e):
    v=e[...,:1,:]-e
    return np.stack([(b).sum(axis=-3) for b in [e**2,e[...,:1,:]*v,v**2]],-1)

def prepare():
    d=pd.read_csv(local/'d.csv')
    pred=dict(np.load(local/'locked_1a.npz'))
    sel=np.load(local/'inputs.npz')['sel']
    data=np.load(local/'verified.npz')
    y=data['y'][sel,26:,5:7]
    ph=data['ph'][sel,25:]
    age=data['age'][sel]
    phi=np.unwrap(ph[:,:,0])-ph[:,:1,0]
    assert np.isfinite(y).all() and ((age>=0)&(age<=.06)).all()
    assert ((np.diff(phi)>0)&(np.diff(phi)<np.pi)).all() and (ph[:,:,1]>0).all()
    err=y[:,:,None,:]-np.stack(list(pred.values()),2)
    assert list(pred)[0]=='A' and np.isfinite(err).all()
    steps=measures(err[:,:,None])
    scores={'all':steps.mean(1),'near':steps[:,:10].mean(1),'mid':steps[:,10:25].mean(1),
            'far':steps[:,25:].mean(1),'end':steps[:,-1],'fixed':steps[:,5:10].mean(1)}
    direct=0.
    closure=0.
    for k,name in enumerate(['first','second'],1):
        vals=[]
        for i,(p,e) in enumerate(zip(phi,err)):
            parts=beat(p,e,k)
            vals.append(np.stack([measures(h) for h in parts]))
            if i%89==0:
                lo,hi=np.interp(np.arange(k-1,k+1)*2*np.pi,p,np.arange(51))
                if k==1:
                    lo=1.
                t=np.unique(np.clip(np.arange(1,51),lo,hi))
                interp=np.stack([np.interp(t,np.arange(1,51),col) for col in e.reshape(50,-1).T])
                check=np.trapz(interp**2,t)/(hi-lo)
                direct=max(direct,abs(check-vals[-1][0,:,:,0].ravel()).max())
        vals=np.stack(vals,1)
        closure=max(closure,abs(vals[0]-vals[1:].sum(0)).max())
        for s,h in zip(['','_trend','_sync','_rest'],vals):
            scores[name+s]=h
    def gap(a):
        return abs(a[...,:1,:,0]-a[...,0]-2*a[...,1]+a[...,2]).max()
    checks={'beat_subset':direct,'projection':closure,'gain_identity':max(map(gap,[steps,*scores.values()]))}
    assert max(checks.values())<=1e-8
    np.savez(local/'scores.npz',arms=list(pred),steps=steps,**scores)
    return checks

def masks():
    z=np.load(cache/'locked.npz')
    return dict(TS=np.ones(4082,bool),TSX=z['Xok'],TSXL=z['Xok']&z['Lok'])

def verify():
    z=np.load(local/'scores.npz')
    d=pd.read_csv(local/'d.csv')
    arms=list(z['arms'])
    def daily(group,part,arm,j):
        mask=masks()[group]
        m=z[part][:,:,:,0]
        v=m[:,arms.index(arm),j] if arm!='G' else m[:,0,j]-m[:,1,j]
        return pd.Series(v[mask],index=d.index[mask]).groupby([d.date,d.flight]).mean().groupby(level=0).mean()
    days=table(A,'daily').set_index(['group','part','axis','metric','date']).sort_index()
    macro=table(A,'summary').set_index(['group','part','axis','metric']).sort_index()
    bdays=table(H,'forecast_days').set_index('date')
    bmacro=table(H,'forecasts').set_index(['axis','arm'])
    checks={}
    for group,old,new in [('TSX','TSX-G',['A','B','BX','G']),('TSXL','L',['BL'])]:
        for part,prior in [('first','total'),('second','second')]:
            for metric,arm in zip(old.replace('-',''),new):
                for j,axis in enumerate('pq'):
                    val=daily(group,part,arm,j)
                    key=(group,prior,axis,metric)
                    assert len(val)==12 and val.index.equals(days.loc[key].index)
                    checks['_'.join(key)]=max(abs(val-days.loc[key].value).max(),abs(val.mean()-macro.loc[key,'mean']))
    for j,axis in enumerate('pq'):
        for old,new in zip('TSM','ABC'):
            val=daily('TS','fixed',new,j)
            assert val.index.equals(bdays.index)
            checks['2B_'+axis+old]=max(abs(val-bdays[old+'_'+axis]).max(),abs(val.mean()-bmacro.loc[(axis,old),'mse']))
    assert np.isfinite(list(checks.values())).all() and max(checks.values())<=1e-8
    return checks

if __name__=='__main__':
    checks=prepare()
    checks.update(verify())
    print('max absolute error',max(checks.values()))
    pd.Series(checks,name='max_abs').rename_axis('check').to_csv('checks.csv')
