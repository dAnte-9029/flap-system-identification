"""Far-band moments from fixed TS predictions. Keep the cross term at each lead."""
from common import *
import pandas as pd

m = t.Mission()
rows = []
far = pd.read_csv(D/'far.csv')
for n in C['main']+['POEM']:
    results = []
    for f in range(3):
        keys = m.keys(f,support='dense')
        i = m.positions(f,'eval',keys)
        mask = m.ts[i]
        frame = m.rows.iloc[i[mask]]
        w = 1/(frame.groupby('flight').flight.transform('size')*
               frame.groupby('date').flight.transform('nunique')*12)
        y = m.labels(keys[mask])[:,25:]
        a = y-y.mean(1,keepdims=True)
        for s in C.get(n,C['seeds']):
            p = np.load(O/f'{n}-{f}-{s}'/'dense.npy',mmap_mode='r')[mask,25:].astype(float)
            b = p-p.mean(1,keepdims=True)
            mu = (p-y).mean(1,keepdims=True)
            e = b-a
            terms = [(p-y)**2,p-y,mu**2+np.zeros_like(e),e**2,2*mu*e,a*a,b*b,a*b]
            results.append(np.stack([np.einsum('i,ijk->jk',w.to_numpy(),v) for v in terms]))
    mse,bias,mean2,center,cross,u,v,cov = np.sum(results,0)/len(C.get(n,C['seeds']))
    np.testing.assert_allclose(mse,mean2+center+cross,atol=1e-12)
    np.testing.assert_allclose(cross.mean(0),0,atol=1e-12)
    ref = far[far.model==n].set_index('axis').loc[t.axes]
    np.testing.assert_allclose(mse.mean(0),ref.mse)
    np.testing.assert_allclose(center.mean(0),ref.centered)
    for j in range(25):
        for l,axis in enumerate(t.axes):
            rows.append(dict(model=n,ms=520+j*20,axis=axis,mse=mse[j,l],bias=bias[j,l],
                             mean2=mean2[j,l],centered=center[j,l],cross=cross[j,l],
                             truth=np.sqrt(u[j,l]),prediction=np.sqrt(v[j,l]),covariance=cov[j,l]))
pd.DataFrame(rows).to_csv(D/'far_steps.csv.gz',index=False,float_format='%.10g')
