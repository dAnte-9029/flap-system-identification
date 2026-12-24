from fit import base,phase_cells,source,cat
from common import data,assets,model,np,json,old

m,y,u,past,angle=data()
a=np.load(old/'history.npz')['coef']
for f,c in enumerate(json.loads((assets.prior/'clock.json').read_text())):
    s=np.flatnonzero(m.fold.values==f)[:8]
    z,r,p=y[s],u[s],past[s]
    mask=z.copy()
    mask[:,26:]=np.nan
    padded=np.pad(p,((0,0),(0,50),(0,0)),constant_values=np.nan)
    for k in range(50):
        for d in (False,True):
            for drive in (False,True):
                b,t=base(z,r,p,c,k,d,drive)
                ref=r.copy()
                ref[:,27+(k if d or drive else 0):]=np.nan
                if not d:
                    ref[:,27:,:2]=np.nan
                if d and not drive:
                    ref[:,27:27+k,2]+=1
                alt,theta=base(mask,ref,padded,c,k,d,drive)
                eq=np.testing.assert_array_equal
                eq(theta,t)
                assert np.isfinite(b).all() and b.shape[1]==174+3*k*d
                eq(alt[:,89+3*k*d:],b[:,89+3*k*d:])
                eq(alt[:,:89+3*k*d],cat(z[:,25],ref[:,:27+k*d]))
                _,_,orig,expected=model.features(z,r,p,c,k,not drive)
                eq(t,expected)
                eq(b[:,89+3*k*d:],orig[:,89+3*k:])
                if d and drive:
                    eq(b,orig)
        obs=angle[s,k]
        cells=phase_cells(b,a[s],t,obs)
        eq(cells['00_BL'],cells['01_BLH'][:,:-32])
        eq(cells['10_BL'],cells['11_BLH'][:,:-32])
        eq(cells['10_BLH'][:,-32:],cells['00_BLH'][:,-32:])
        eq(cells['11_BLH'][:,-32:],cells['01_BLH'][:,-32:])
        eq(cells['10_BL'][:,-96:-92],assets.B(obs))
        eq(cells['10_BL'][:,-92:],cells['00_BL'][:,-92:])
        eq(cells['10_BL'][:,:-96],cells['00_BL'][:,:-96])
        h=model.rotate(a[s,2:],t)
        for g,ix in [('p',[5]),('q',[6]),('xy',[2,3])]:
            own,other=source(a[s],h,b,g)
            part=a[s,:2] if g=='xy' else h
            for x,j in [(own,ix),(other,[v for v in range(8) if v not in ix])]:
                eq(x[:,-len(j)*part.shape[1]:].reshape(8,part.shape[1],-1),part[:,:,j])
from fit import oracle
assert set(oracle)=={mode+k for mode in ['fixed','refit'] for k in cells if not k.startswith('00')}
print('all folds and steps passed')
