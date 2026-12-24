import numpy as np
from model import history,rotate,features,design,predict,standardize,weights

def independent(x,i,j,w,y,pred):
    # Augmented least squares, intercept explicitly included.
    z=standardize(x,i,w)
    Z=np.c_[np.ones(len(z)),z]
    reg=.1*np.eye(Z.shape[1])[1:]
    rhs=np.vstack([np.sqrt(w[:,None])*y,np.zeros((len(reg),y.shape[1]))])
    beta=np.linalg.lstsq(np.vstack([np.sqrt(w[:,None])*Z[i],reg]),rhs,rcond=None)[0]
    return abs(Z[j]@beta-pred).max()

def prefix(y,u,ph,clock):
    alt=y.copy()
    alt[:,26:]=np.nan
    mp=ph.copy()
    mp[:,26:]=np.nan
    for window in ([0,25],[8,24]):
        np.testing.assert_array_equal(history(y,ph,window)[0],history(alt,mp,window)[0])
    for k in range(50):
        for held in (False,True):
            ref=u.copy()
            ref[:,27 if held else 27+k:]=np.nan
            full=features(y,u,ph,clock,k,held)
            masked=features(alt,ref,mp,clock,k,held)
            for a,b in zip(full,masked):
                assert np.isfinite(a).all()
                np.testing.assert_array_equal(a,b)
            c=full[0]
            np.testing.assert_array_equal(c[:,:8],y[:,25])
            np.testing.assert_array_equal(c[:,8:89],u[:,:27].reshape(len(u),-1))
            np.testing.assert_array_equal(c[:,-3:],u[:,26 if held else 26+k])

def synthetic():
    rng=np.random.default_rng(20261224)
    n=32
    a=rng.normal(size=(n,6,8))
    ph=rng.normal(size=(n,76,2))
    t=np.linspace(-.5,.5,25)
    ph[:,:25,0]=(t*15+np.pi)%(2*np.pi)
    y=rng.normal(size=(n,76,8))
    y[:,:25]=design(t,ph[:,:25,0])@a
    h=history(y,ph,[0,25])[0]
    theta=np.linspace(-9,10,n)
    rot=rotate(a[:,2:],theta)
    errors=dict(harmonic=abs(a-h).max(),inverse=abs(rotate(rot,-theta)-a[:,2:]).max(),
                wrap=abs(rot-rotate(a[:,2:],theta+2*np.pi)).max())
    prefix(y,rng.normal(size=(n,76,3)),ph,dict(delay=5,p=.9,bias=2,gain=1))
    x=np.c_[rng.normal(size=(n,6)),np.ones(n)]
    i,j=np.arange(23),np.arange(23,n)
    w=np.arange(1.,24)
    w/=w.sum()
    target=y[i,26,2:]
    errors['synthetic_ridge']=independent(x,i,j,w,target,predict(x,i,j,w,target,'ridge',.01))
    z=standardize(x,i,w)
    K=np.exp(-.5*((z[:,None]-z[i])**2).mean(2))
    G=np.c_[K,np.ones(n)]
    G[i,i]+=.001/w
    sol=np.linalg.solve(np.vstack([G[i],np.r_[np.ones(len(i)),0]]),
                        np.vstack([target,np.zeros(6)]))
    errors['synthetic_kernel']=abs(G[j]@sol-predict(x,i,j,w,target,'rbf',.001)).max()
    assert max(errors.values())<1e-8
    return errors
