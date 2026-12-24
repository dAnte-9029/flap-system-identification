from common import assets,old,local,np,pd,model,score,parent,reuse,json
from importlib.metadata import version
import sys

assert sys.version.split()[0]==assets.config['versions']['python']
for name,v in assets.config['versions'].items():
    if name!='python':
        assert version(name)==v
local.mkdir(mode=0o700)
assets.local=local
m,y,u,ph,clocks=assets.audit()
pd.testing.assert_frame_equal(m,pd.read_csv(old/'selected.csv'))
keys=['date','fold','flight']
pd.testing.assert_frame_equal(m.groupby(keys).size().reset_index(name='TS'),
                              pd.read_csv(parent/'coverage.csv')[keys+['TS']])
assert len(m)==4082 and m.flight.nunique()==73 and m.date.nunique()==12
checks={}
with np.load(old/'history.npz') as h:
    # Verify the cached full-rank solution through normal equations.
    X=assets.design(np.linspace(-.5,.5,25),ph[:,:25,0])
    assert (h['rank']==6).all() and h['cond'].max()<4.07
    score.check(checks,'history',X.transpose(0,2,1)@(X@h['coef']-y[:,:25]))
risk=pd.read_csv(parent/'risk.csv').set_index(['method','case','arm','axis','period'])
days=sorted(m.date.unique())
t=score.boundaries(ph[:,25:])
with np.load(old/'locked.npz') as z:
    for name,labels in reuse.items():
        cols=[model.axes.index(a) for a in labels]
        pred=z[name][:,:,cols]
        assert np.isfinite(pred).all()
        values=score.aggregate(m,y[:,26:,2:][:,:,cols]-pred,t,checks)
        rows=[(*name.split('_'),a,p) for p in score.periods for a in labels]
        ref=risk.loc[rows]
        daily=values[:12,:59].reshape(12,-1).T
        score.check(checks,'daily',daily-ref[days].values)
        score.check(checks,'macro',daily.mean(1)-ref.mse.values)
np.savez(local/'support.npz',y=y,u=u,past=ph[:,:26],angle=ph[:,26:,0])
(local/'verified.json').write_text(json.dumps(checks))
print(checks)
