"""Verify frozen daily tables, complete matched evaluation, budgets and outputs."""
import io
import subprocess
import pandas as pd
from design import *


def frozen():
    for k in ('TS','dense'):
        raw = subprocess.check_output(['git','show',C['base']+f':experiments/mission_p1_s02_t04/daily_{k}.csv.gz'])
        ref = pd.read_csv(io.BytesIO(raw),compression='gzip')
        for (n,f,s),a in ref.groupby(['model','fold','seed']):
            with np.load(old/f'{n}-{f}-{s}'/'scores.npz') as z:
                assert list(a.date.unique())==list(z['dates'])
                assert a.period.tolist()==score.periods*4
                np.testing.assert_allclose(a[score.cols].to_numpy(),z[k].reshape(-1,9),rtol=1e-8)
    for n,f,s in members:
        net = model(n,s)
        init = br.model('BR',s)
        for k,w in net.named_parameters():
            if k.startswith(('direct.','blocks.','z.')) or (k.startswith(('h.','r.')) and C['widths'][n][0]==56):
                assert torch.equal(w,init.get_parameter(k))
        if n.startswith('J') or n=='G':
            assert not net.out[0].weight[:,C['widths'][n][0]+23:].any()
        if net.additive:
            assert not net.nodes.any()
    print('T04 daily risks, common layers and zero initialization verified')


def final():
    a = pd.read_csv(D/'members.csv')
    assert set(zip(a.model,a.fold,a.seed))==set(members) and len(a)==54
    assert a.updates.sum()==432000 and a.windows.sum()==38707200
    np.testing.assert_allclose(a[t.axes].sum(1),a.loss,rtol=1e-6)
    for n,f,s in members:
        path = O/f'{n}-{f}-{s}'
        assert np.load(path/'dense.npy',mmap_mode='r').shape==([6658,7756,17672][f],50,6)
    for k in ('TS','dense'):
        x = pd.read_csv(D/f'daily_{k}.csv.gz')
        assert len(x)==9*3*12*59 and not x.duplicated(['model','date','period','seed']).any()
        np.testing.assert_allclose(x.vel,x[t.axes[:3]].sum(1),rtol=1e-8)
        np.testing.assert_allclose(x.rate,x[t.axes[3:]].sum(1),rtol=1e-8)
    p = pd.read_csv(D/'pairs.csv.gz').query('mode=="TS"')
    for n in ['J','Add']:
        def select(a,b):
            return p.query('candidate==@a and opponent==@b').candidate_mse.to_numpy()
        np.testing.assert_allclose(select('int_'+n,'zero'),select(n+'-xy',n)-select(n,'BR')
                                    -select('BR-xy','BR')+select('BR',n),atol=1e-8)
    assert len(pd.read_csv(D/'cost.csv'))==18
    print('54 final members, 432000 updates, 38707200 windows, daily and interaction checks passed')


if __name__=='__main__':
    import sys
    frozen() if sys.argv[1]=='frozen' else final()
