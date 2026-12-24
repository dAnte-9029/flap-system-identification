"""Independent subset checks and published table consistency."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from assets import local, table, A, V

d=pd.read_csv(local/'d.csv')
raw=pd.read_csv(local/'roster.csv')
cov=pd.read_csv('coverage.csv')
ref=table(A,'coverage')
# Reattach anonymous flight index by first appearance in ordered train.
paths={p.name:p for p in map(Path,table(V,'sources').source)}
roster=pd.read_csv(paths['train.csv.gz'],usecols=['flight'])
assert np.array_equal(pd.factorize(roster.flight)[0],raw.flight)
ref['flight']=pd.Index(roster.flight.unique()).get_indexer(ref.flight)
pd.testing.assert_frame_equal(cov.sort_values('flight').reset_index(drop=True),
                              ref[cov.columns].sort_values('flight').reset_index(drop=True))
z=np.load(local/'inputs.npz')
u,x,a=z['u'],z['x'],z['a']
pred=np.load(local/'locked_1a.npz')
obs=np.load(local/'verified.npz')['y'][z['sel'],26:,5:7]
coef=pd.read_csv('coef.csv').query("fit=='main'").set_index(['fold','axis'])
error=0.
for f,c in enumerate(json.loads((local/'clock.json').read_text())):
    match=np.load(local/f'matches{f}.npz')
    for date,sub in d[d.fold==f].groupby('date'):
        for i in sub.index[[0,-1]]:
            h=[x[i,1]]
            for j in range(26-int(c['delay']),76-int(c['delay'])):
                target=c['bias']+u[i,j,2]*c['gain']
                h.append(target+c['p']*(h[-1]-target))
            m=sum(a[j] for j in match['nn'][i])/12
            for k in range(1,51):
                phase=x[i,0]+2*np.pi*np.trapz(h[:k+1],dx=.02)
                wave=np.exp(1j*phase*np.arange(1,3))
                for j,axis in enumerate('pq'):
                    row=coef.loc[(f,axis)]
                    weight=np.interp(k*20,[20,200,500,1000],row[['E20','E200','E500','E1000']].to_numpy(float))
                    v=m[:,j]+weight*(a[i,:,j]-m[:,j])
                    expected=x[i,7+j]+(wave@(v[::2]-1j*v[1::2])).real
                    error=max(error,abs(expected-pred['E'][i,k-1,j]))
c=pd.read_csv('contrasts.csv')
main=c.query("support=='TS' and period=='all' and unit=='raw' and diff=='D-E'").set_index('axis')
delta=((obs-pred['D'])**2-(obs-pred['E'])**2).mean(1)
days=[]
for date,g in d.groupby('date'):
    days.append(np.mean([delta[t.index].mean(0) for _,t in g.groupby('flight')],0))
days=np.stack(days)
sample=np.random.default_rng(20261224).choice(12,(4000,12))
ci=np.percentile(days[sample].mean(1),[1.25,98.75],axis=0)
diff=max(abs(days.mean(0)-main.loc[list('pq'),'mean'].values).max(),
         abs(ci-main.loc[list('pq'),['lo','hi']].values.T).max())
risk=pd.read_csv('risk.csv')
base=risk[risk.arm=='A'].set_index(['support','period','axis']).mse
t=risk.set_index(['support','period','axis'])
identity=abs(base.reindex(t.index)-t.mse-2*t.ev+t.vv).max()
assert max(error,diff,identity)<1e-8
print('24-window P2/E, primary CI, published gain closure',error,diff,identity)
pd.Series(dict(P2_E=error,primary=diff,published_identity=identity),name='max_abs').rename_axis('check').to_csv('independent.csv')
