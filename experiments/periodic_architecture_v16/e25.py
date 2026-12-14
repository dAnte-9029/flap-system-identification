"""Frozen E25 tables. This module needs no prediction cache or native records."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import yaml

D = Path(__file__).resolve().parent
O = D / 'results'
V = D.parent / 'periodic_architecture_v15'
ARCH = D.parents[2] / 'periodic-dynamics-architecture-comparison-v15/experiments' / V.name
C = D / 'cache'
cfg = yaml.safe_load((D/'research.yaml').read_text())
pops = cfg['populations']
models, seeds, axes = (cfg[k] for k in ('models','seeds','axes'))
keys = ['flight','model','seed']
labels = dict(input_C='C', self_plus='plus', base_C='base', both_C='both',
              input_B='B', input_D='D', input_H='H', input_N='N')
conditions = ['A', *labels]
assert __debug__


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+'\n')


def compare(log, key, a, b, tol=(1e-10,0)):
    np.testing.assert_allclose(a,b,atol=tol[0],rtol=tol[1],equal_nan=False)
    log[key] = max(log.get(key,0.),float(np.max(abs(np.asarray(a)-np.asarray(b)))))


def original(pop):
    d = pd.read_parquet(V/'results'/pop/'flight_seed.parquet')
    assert not d.duplicated(['stage','condition','metric',*keys]).any()
    return d.set_index(['stage','condition','metric',*keys]).sort_index()


def tables(pop):
    src = original(pop)
    out = O/pop
    out.mkdir(exist_ok=True)
    flights = sorted(src.index.unique('flight'))
    grid = pd.MultiIndex.from_product([flights,models,seeds],names=keys)
    assert len(flights)==pops[pop][0]
    rows = []
    for j,stage in enumerate(['E23','E24']):
        base = src.loc[stage,'A','J']
        assert grid.equals(base.index)
        assert (base.windows>0).all() and base.windows.sum()==6*pops[pop][1+2*j]
        def read(key,metric):
            a = src.loc[stage,key,metric]
            assert a.windows.equals(base.windows) and np.isfinite(a[axes]).all().all()
            return a[axes]
        a = read('A','J')
        for key in cfg[stage]:
            z = read(key,'J')
            if j:
                read('H','reconstruction')
                continue
            p = read(key,'avg_shift_sq')
            assert (p>=0).all().all()
            for axis in axes:
                rows.append(pd.DataFrame(dict(windows=base.windows,axis=axis,condition=key,
                    stage=stage,A=a[axis],J=z[axis],Delta=(z-a)[axis],P=p[axis],K=(z-a-p)[axis])))
    df = pd.concat(rows).reset_index()
    df.to_parquet(out/'table.parquet',index=False)
    print(pop,len(df),'paired flight-seed-axis rows')
