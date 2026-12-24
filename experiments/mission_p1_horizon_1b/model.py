"""Direct multi-response prediction with an unpenalized intercept."""
import numpy as np
import pandas as pd
from scipy.linalg import solve
from assets import B, design, config, here

axes='vx vy vD p q r'.split()
channels=['roll','pitch']+axes
core=['B','BL','BH','BLH']

def weights(m):
    w=1/(m.date.nunique()*m.groupby('date').flight.transform('nunique')*
         m.groupby('flight').flight.transform('size'))
    assert abs(w.sum()-1)<1e-12
    return w.to_numpy()

def history(y,ph,window):
    s=slice(*window)
    p=ph[:,s,0]
    v=y[:,s]
    X=design(np.linspace(-.5,.5,p.shape[1]),p)
    U,D,V=np.linalg.svd(X,full_matrices=False)
    ok=D>D[:,:1]*config['rcond']
    inv=np.divide(1.,D,out=np.zeros_like(D),where=ok)
    coef=(V.transpose(0,2,1)*inv[:,None,:])@(U.transpose(0,2,1)@v)
    rms=np.sqrt(((X@coef-v)**2).mean(1))
    cov=np.ptp(np.unwrap(p),axis=1)/(2*np.pi)
    return coef,ok.sum(1),D[:,0]/D[:,-1],rms,cov

def rotate(a,theta):
    c,s=B(theta).reshape(len(a),2,2).transpose(2,0,1)
    x,y=a[:,::2],a[:,1::2]
    return np.stack([x*c[:,:,None]+y*s[:,:,None],y*c[:,:,None]-x*s[:,:,None]],2).reshape(a.shape)

def features(y,u,ph,clock,k,held=False):
    ref=u[:,:27+k] if not held else np.concatenate(
        [u[:,:27],np.repeat(u[:,26:27],k,axis=1)],1)
    t,h=ph[:,25].T
    C=np.column_stack([y[:,25],ref.reshape(len(y),-1)])
    start=np.column_stack([B(t),h])
    for j in range(k+1):
        idx=26+j-int(clock['delay'])
        assert 0<=idx<=26+j
        hz=h*clock['p']+(1-clock['p'])*(clock['bias']+clock['gain']*ref[:,idx,2])
        t=t+.02*np.pi*(h+hz)
        h=hz
    CP=np.column_stack([C,start,B(t),h])
    mech=np.concatenate([B(ph[:,:25,0])[:,:,:2],ph[:,:25,1:2]],2)
    base=np.column_stack([CP,mech.reshape(len(y),-1)])
    return C,CP,base,t

def matrices(y,u,ph,clock,k,coef,short,old):
    C,CP,base,t=features(y,u,ph,clock,k)
    def groups(a,theta):
        return a[:,:2],rotate(a[:,2:],theta)
    def four(b,l,h):
        return dict(B=b,BL=cat(b,l),BH=cat(b,h),BLH=cat(b,l,h))
    def cat(*arrays):
        return np.column_stack([a.reshape(len(a),-1) for a in arrays])
    l,h=groups(coef,t)
    r=y[:,:25]
    main=dict(C=C,CP=CP,**four(base,l,h),BR=cat(base,r),BLHR=cat(base,l,h,r))
    yield 'main',main
    if old is not None:
        j=old>=0
        o=rotate(coef[old[j],2:],t[j])
        bl,blh=main['BL'][j],main['BLH'][j]
        yield 'old',dict(BL=bl,BLH=blh,BLO=cat(bl,o),BLHO=cat(blh,o))
    yield 'form',dict(static=cat(base,l,coef[:,2:]),inphase=cat(base,l,h[:,::2]))
    _,_,b,th=features(y,u,ph,clock,k,True)
    yield 'held',four(b,*groups(coef,th))
    small=four(base,*groups(short,t))
    yield 'short',{a:small[a] for a in core[1:]}
    for case in ('weak','strong'):
        yield case,{a:main[a] for a in core}

def standardize(x,i,w):
    tr=x[i]
    keep=np.ptp(tr,axis=0)>0
    z=x[:,keep]-w@tr[:,keep]
    z/=np.sqrt(w@(z[i]**2))
    assert np.max(abs(w@z[i]))<1e-8 and np.max(abs(w@z[i]**2-1))<1e-8
    return z

def predict(x,i,j,w,target,method,penalty):
    z=standardize(x,i,w)
    a,b=z[i],z[j]
    mean=w@target
    yc=target-mean
    if method=='ridge':
        gram=(a.T*w)@a
        gram.flat[::len(gram)+1]+=penalty
        return mean+b@solve(gram,a.T@(w[:,None]*yc),assume_a='pos')
    # Center both blocks on the same training distribution.
    assert method=='rbf'
    norm=np.einsum('ij,ij->i',a,a)
    def kernel(q):
        K=q@a.T
        K-=.5*norm
        K-=.5*np.einsum('ij,ij->i',q,q)[:,None]
        K/=a.shape[1]
        return np.exp(K,out=K)
    K=kernel(a)
    r=K@w
    avg=w@r
    K-=r
    K-=r[:,None]
    K+=avg
    assert abs(K@w).max()<1e-8
    K.flat[::len(w)+1]+=penalty/w
    alpha=solve(K,yc,assume_a='pos',overwrite_a=True)
    E=kernel(b)
    E-=(E@w)[:,None]
    return mean+(E-r+avg)@alpha

def donors(m,y,u,ph):
    old=np.full(len(m),-1)
    for _,g in m.groupby(['flight','segment']):
        g=g.sort_values('t_us')
        t=g.t_us.values
        pos=np.searchsorted(t,t-5000000,side='right')-1
        ok=(pos>=0)&(t-t[pos]<=10000000)
        old[g.index.values[ok]]=g.index.values[pos[ok]]
        for i,now in zip(g.index,t):
            pool=g.index[(t<=now-5000000)&(t>=now-10000000)]
            assert old[i]==(pool[-1] if len(pool) else -1)
    j=np.flatnonzero(old>=0)
    v=old[j]
    for key in ['flight','date','segment','fold']:
        assert np.array_equal(m[key].values[j],m[key].values[v])
    dt=(m.t_us.values[j]-m.t_us.values[v])/1e6
    assert ((dt>=5)&(dt<=10)).all()
    extra=pd.DataFrame(dict(gap_s=dt),index=j)
    for name,a in zip(channels+['roll_ref','pitch_ref','thrust','Hz'],
                      [*y[:,25].T,*u[:,26].T,ph[:,25,1]]):
        extra[name]=abs(a[j]-a[v])
    keys=['date','fold','flight']
    g=m.join(extra).groupby(keys)
    cov=g.size().rename('TS').to_frame().join(g.gap_s.count().rename('old'))
    cov=cov.join(g.gap_s.agg(['min','max'])).join(g[list(extra)].mean())
    cov.to_csv(here/'coverage.csv')
    return old if m.iloc[j].date.nunique()==12 else None
