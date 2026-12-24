"""Verify only V25 train. No import of earlier programs, no unpickling."""
from pathlib import Path
from hashlib import sha256
import io, json, os, pickletools, subprocess, zipfile
import numpy as np
import pandas as pd

P='9f2e842f543183297def2e298b484173aae8a404'
root=Path(subprocess.check_output(['git','rev-parse','--absolute-git-dir'],text=True).strip()).parent
A='mission_response_persistence_2a'
H='mission_harmonic_readout_2b'
V='mission_propagation_cross_date_v25'
cache=root/'.worktrees/mission-response-persistence-2a/experiments'/A/'local'
here=Path(__file__).resolve().parent
local=here/'local'
prior=root/'outputs/mission-p1-horizon-1a/local'
config=json.loads((here/'config.json').read_text())
assert P==config['parent']
def table(folder,name):
    return pd.read_csv(io.BytesIO(subprocess.check_output(['git','show',f'{P}:experiments/{folder}/{name}.csv'])))

def keys(d):
    return sha256(d['key idx t_us date flight'.split()].to_csv(index=False).encode()).hexdigest()

def clock(path,f):
    with zipfile.ZipFile(path) as z:
        name,=[n for n in z.namelist() if n.endswith('/data.pkl')]
        ops=[(op.name,x) for op,x,_ in pickletools.genops(z.read(name))
             if op.name not in ('BINPUT','LONG_BINPUT')]
    def after(key):
        return ops.index(('BINUNICODE',key))+1
    assert ops[after('fold')][1]==f and ops[after('seed')][1]==17
    i=after('clock')
    assert ops[i:i+2]==[('EMPTY_DICT',None),('MARK',None)]
    i+=2
    c={}
    while ops[i][0]!='SETITEMS':
        assert ops[i][0]=='BINUNICODE' and ops[i+1][0]=='BINFLOAT'
        c[ops[i][1]]=ops[i+1][1]
        i+=2
    assert c['delay']==[5,5,4][f]
    return c

def audit():
    paths={Path(k).name:(Path(k),v) for k,v in table(V,'sources').values}
    def checked(name):
        path,expected=paths[name]
        assert path.is_file() and sha256(path.read_bytes()).hexdigest()==expected,name
        return path
    d=pd.read_csv(checked('train.csv.gz'))
    assert len(d)==32086 and d.split.eq('train').all() and d['mode'].eq(3).all()
    assert not d.duplicated(['key','idx']).any() and keys(d)==paths['train_ordered_keys'][1]
    ident=d['flight key log sha256 date fold'.split()].drop_duplicates()
    assert len(ident)==73 and ident.nunique().tolist()==[73]*4+[12,3]
    assert set(ident.flight)==set(table(A,'timing').flight)
    pd.testing.assert_frame_equal(d.groupby(['fold','date','flight']).size().reset_index(name='windows'),table(V,'support'))
    for r in table(V,'contract').query('seed==17').itertuples():
        a,b=d[d.fold!=r.fold],d[d.fold==r.fold]
        assert (keys(a),keys(b),len(a),len(b))==(r.fit_keys,r.eval_keys,r.fit,r.eval)
        assert not set(a.sha256)&set(b.sha256) and not set(a.date)&set(b.date)
        assert sorted(b.date.unique())==['2026-09-'+i for i in ['06 14 18 25','11 15 23 27','12 17 24 29'][r.fold].split()]
    clocks=[clock(checked(f'wide_17_fold{i}.pt'),i) for i in range(3)]
    assert clocks==json.loads((cache/'clocks.json').read_text())
    y,u,o=[np.load(checked('train_'+n+'.npy')).astype(float) for n in ('y','u','phase')]
    assert [v.shape[1:] for v in (y,u,o)]==[(76,8),(76,3),(2,)] and all(len(v)==len(d) for v in (y,u,o))
    with np.load(cache/'grid.npz') as g:
        ph,age=g['ph'],g['age']
    for _,grp in d.groupby('flight'):
        r=grp.iloc[0]
        assert sha256(r.log.encode()).hexdigest()[:16]==r.key
        i=grp.index
        with np.load(checked(r.key+'.npz')) as z:
            ix=grp.idx.values[:,None]+np.arange(-25,51)
            assert ix.min()>=1
            eq=np.testing.assert_array_equal
            eq(z['time'][ix],grp.t_us.values[:,None]+20000*np.arange(-25,51))
            eq(z['phase'][ix],ph[i])
            eq(z['age'][ix],age[i])
            eq(ph[i,25],o[i])
            eq(z['rates'][ix],y[i,:,5:])
            np.testing.assert_allclose(z['ref'][ix-1],u[i],atol=1e-6)
            # V9 support.physical, evaluated in the frame fixed at index 25.
            q=z['q'][ix].astype(float)
            q/=np.linalg.norm(q,axis=-1,keepdims=True)
            w,x,b,a=np.moveaxis(q,-1,0)
            roll=np.arctan2(2*(w*x+b*a),1-2*(x*x+b*b))
            pitch=np.arcsin(np.clip(2*(w*b-a*x),-1,1))
            yaw=np.arctan2(2*(w*a+x*b),1-2*(b*b+a*a))[:,25:26]
            c,s=np.cos(yaw),np.sin(yaw)
            n,e,v=np.moveaxis(z['vel'][ix],-1,0)
            eq(np.stack([roll,pitch,c*n+s*e,-s*n+c*e,v],-1).astype('f4'),y[i,:,:5])
            for _,seg in grp.groupby('segment'):
                lo,hi=seg.idx.min(),seg.idx.max()
                assert (np.diff(z['time'][lo-26:hi+51])==20000).all()
                assert (seg.t_us-20000*seg.idx).nunique()==1
    assert d.segment.notna().all()
    with np.load(prior/'verified.npz') as z:
        for k,v in dict(y=y,u=u,ph=ph,age=age).items():
            eq(z[k],v)
    assert clocks==json.loads((prior/'clock.json').read_text())
    raw=d[['date','fold','flight','t_us']].assign(flight=pd.factorize(d.flight)[0])
    pd.testing.assert_frame_equal(raw,pd.read_csv(prior/'roster.csv'))
    sel,x,a=selection(raw,y[:,:26],u[:,:26],ph[:,:26],age[:,:26])
    for file in [cache/'locked.npz',prior/'inputs.npz']:
        with np.load(file) as z:
            eq(z['sel'],sel)
            for k,v in [('x',x[sel]),('a',a[sel])]:
                np.testing.assert_allclose(z[k],v,atol=1e-10,rtol=0)
            if file.parent==prior:
                eq(z['u'],u[sel])
    for r in table(H,'support').itertuples():
        j=sel & (d.fold==r.fold)
        assert j.sum()==r.windows and keys(d[j])==r.selected_keys
    m=raw[sel].reset_index(drop=True)
    pd.testing.assert_frame_equal(m,pd.read_csv(prior/'d.csv'))
    assert m.groupby('fold').size().tolist()==config['counts']
    assert m.sort_values('t_us').groupby('flight').t_us.diff().min()>1500000
    m['segment']=d.segment.values[sel]
    m['idx']=d.idx.values[sel]
    m.to_csv(local/'selected.csv',index=False)
    return m,y[sel],u[sel],ph[sel],clocks

# Same eligibility and historical identity checks as 1A construct.py.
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


def selection(d, y, u, ph, age):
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
    return chosen,x,a
