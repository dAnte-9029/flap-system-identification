"""Verify only V25 train. No import of earlier programs, no unpickling."""
from pathlib import Path
from hashlib import sha256
import io, json, os, pickletools, subprocess, zipfile
import numpy as np
import pandas as pd

P='21c2578d80a5317fcb515240b30f89f530e07f3e'
root=Path(subprocess.check_output(['git','rev-parse','--absolute-git-dir'],text=True).strip()).parent
A='mission_response_persistence_2a'
H='mission_harmonic_readout_2b'
V='mission_propagation_cross_date_v25'
cache=root/'.worktrees/mission-response-persistence-2a/experiments'/A/'local'
local=Path(os.environ['P1_LOCAL'])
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
        assert (Path.home()/'QgcLogs'/r.log).stat().st_size>0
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
    print('V25 train identity, order, 3 clocks, 73 grids and logs metadata OK')
    d[['date','fold','flight','t_us']].assign(flight=pd.factorize(d.flight)[0]).to_csv(local/'roster.csv',index=False)
    np.savez(local/'verified.npz',y=y,u=u,ph=ph,age=age)
    (local/'clock.json').write_text(json.dumps(clocks))
    for r in table(H,'support').itertuples():
        j=np.load(cache/'locked.npz')['sel'] & (d.fold==r.fold)
        assert j.sum()==r.windows and keys(d[j])==r.selected_keys

if __name__=='__main__':
    audit()
