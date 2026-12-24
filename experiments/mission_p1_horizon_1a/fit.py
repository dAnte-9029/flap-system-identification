"""One locked clock per outer fold, seven-day inner template libraries."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from itertools import product
from assets import local
from construct import B, phase, history

ms=np.arange(20,1001,20)
knots=[20,200,500,1000]
H=np.stack([np.interp(ms,knots,r) for r in np.eye(4)],1)

def weights(d):
    w=1/(d.date.nunique()*d.groupby('date').flight.transform('nunique')*d.groupby('flight').flight.transform('size'))
    assert np.isclose(w.sum(),1)
    return w.to_numpy()

def solve(ev,vv):
    ratio=np.divide(ev,vv,out=np.full_like(ev,np.nan),where=vv>0)
    U=np.clip(np.nan_to_num(ratio),0,1)
    raw=ev.sum()/vv.sum() if vv.sum() else np.nan
    D=np.clip(np.nan_to_num(raw),0,1)
    y=U*0
    nz=vv>0
    y[nz]=ev[nz]/np.sqrt(vv[nz])
    A=np.sqrt(vv[:,None])*H
    rank=np.linalg.matrix_rank(A)
    active=(A!=0).any(0)
    beta=np.zeros(4)
    if rank:
        def ls(M):
            return lsq_linear(M,y,bounds=(0,1),method='bvls',tol=1e-14).x
        beta[active]=ls(A[:,active])
        assert abs(ls(np.sqrt(vv[:,None]))[0]-D)<1e-10
    # Independent enumeration of every face, including the interior.
    Q=A.T@A
    g=H.T@ev
    value=lambda b:b@Q@b-2*b@g
    best=np.inf
    for status in product([-1.,0.,1.],repeat=4):
        b=np.array(status)
        free=b<0
        b[free]=0
        if free.any():
            b[free]=np.linalg.lstsq(Q[free][:,free],(g-Q@b)[free],rcond=None)[0]
        if np.all((b>=0)&(b<=1)):
            best=min(best,value(b))
    assert abs(value(beta)-best)<1e-9 and value(beta)<=value(np.full(4,D))+1e-10
    return D,H@beta,U,[raw,D,*beta,rank,np.linalg.cond(A),abs(value(beta)-best)],ratio

def synthetic():
    for b in [np.full(4,.38),np.array([1,.2,.8,0]),np.zeros(4)]:
        vv=np.arange(1.,51) if b.any() else np.zeros(50)
        D,E,U,s,r=solve(vv*(H@b),vv)
        np.testing.assert_allclose(E,H@b,atol=1e-12)
        np.testing.assert_allclose(U,E,atol=1e-12)
        if not b.any():
            assert D==0 and np.isnan(r).all() and s[6]==0
        if b[0]==.38:
            assert abs(D-.38)<1e-12

def features(x,a,u,z,c):
    basis=B(phase(x[:,:2],u,c))
    m=a[z['nn']].mean(1)
    T=x[:,None,7:9]+basis@m
    delta=a-m
    v=dict(self=basis@delta,X=basis@delta[z['X']],L=basis@delta[z['L']])
    return T,v

def pipeline(d,f,z,c,x,a,u,labels):
    T,v=features(x,a,u,z,c)
    ev=d.fold.values==f
    out={'A':T[ev]}
    rows=[]
    curves=[]
    for case,mask in [('main',~ev),('joint',~ev&z['Xok']&z['Lok'])]:
        t=d[mask]
        if t.date.nunique()!=8:
            assert case=='joint'
            print('missing inner support',f)
            continue
        w=weights(t)
        e=labels[mask]-T[mask]
        for donor in (['self'] if case=='main' else v):
            b=v[donor][mask]
            stats=np.stack([e*b,b*b],1)
            num,den=np.einsum('n,njka->jka',w,stats)
            # Independent aggregation by flight, then date.
            tmp=pd.DataFrame(stats.reshape(len(t),-1),index=t.index)
            check=tmp.groupby([t.date,t.flight]).mean().groupby(level=0).mean().mean().values
            np.testing.assert_allclose(check, np.r_[num,den].ravel(),rtol=0,atol=1e-12)
            coef=[]
            for j,axis in enumerate('pq'):
                D,E,U,s,ratio=solve(num[:,j],den[:,j])
                rows.append([f,case,donor,axis,len(t),t.flight.nunique(),*s])
                coef.append(np.stack([np.full(50,D),E,U]))
                curves.extend([f,case,donor,axis,k,*vals] for k,vals in zip(ms,zip(num[:,j],den[:,j],ratio,U,E,(U==0)|(U==1))))
            D,E,U=np.stack(coef,-1)
            def pred(tag,source,alpha):
                out[tag]=T[ev]+alpha*v[source][ev]
            if case=='main':
                for arm,alpha in zip('BCDEU',[1,.5,D,E,U]):
                    pred(arm,'self',alpha)
                for source in 'XL':
                    pred('B'+source,source,1)
                    pred('E'+source,source,E)
            else:
                pred('J'+donor,donor,E)
    return out,rows,curves

def main():
    synthetic()
    d=pd.read_csv(local/'d.csv')
    inputs=np.load(local/'inputs.npz')
    x,a,u,sel=[inputs[k] for k in ('x','a','u','sel')]
    raw=pd.read_csv(local/'roster.csv')
    data=np.load(local/'verified.npz')
    y,ph,age=[data[k] for k in ('y','ph','age')]
    labels=y[sel,26:,5:7]
    rows=[]
    curves=[]
    predictions={}
    for f,c in enumerate(json.loads((local/'clock.json').read_text())):
        z=dict(np.load(local/f'matches{f}.npz'))
        ev=d.fold.values==f
        out,r,k=pipeline(d,f,z,c,x,a,u,labels)
        # Mask every outer future motion, age and phase before feature construction.
        ym,pm,am=y.copy(),ph.copy(),age.copy()
        for val in (ym,pm,am):
            val[raw.fold.values==f,26:]=np.nan
        sm,xm,am,_=history(raw,ym[:,:26],data['u'][:,:26],pm[:,:26],am[:,:26])
        for left,right in [(sm,sel),(xm[sel],x),(am[sel],a)]:
            np.testing.assert_array_equal(left,right)
        alt,rr,kk=pipeline(d,f,z,c,xm[sel],am[sel],u,ym[sel,26:,5:7])
        pd.testing.assert_frame_equal(pd.DataFrame(r),pd.DataFrame(rr))
        pd.testing.assert_frame_equal(pd.DataFrame(k),pd.DataFrame(kk))
        for name,p in out.items():
            np.testing.assert_array_equal(p,alt[name])
            assert np.isfinite(p).all()
            if name not in predictions:
                predictions[name]=np.full_like(labels,np.nan)
            predictions[name][ev]=p
        rows.extend(r)
        curves.extend(k)
        print('masked predictions & fit OK',f)
    pd.DataFrame(rows,columns='fold fit source axis windows flights rawD D E20 E200 E500 E1000 rank cond face_gap'.split()).to_csv('coef.csv',index=False)
    pd.DataFrame(curves,columns='fold fit source axis ms ev vv rawU U E U_bound'.split()).to_csv('fit_steps.csv',index=False)
    np.savez(local/'locked_1a.npz',**predictions)

if __name__=='__main__':
    main()
