"""Frozen interfaces and V12-only destinations."""
from pathlib import Path
import sys, os, itertools, json, hashlib
import numpy as np
import pandas as pd
import yaml

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RES=HERE/'results'
LOCAL=HERE/'cache'
def old(i):
    return HERE.parent/f'periodic_architecture_v{i}'
def sibling(i):
    return ROOT.parent/f'periodic-dynamics-architecture-comparison-v{i}/experiments/periodic_architecture_v{i}'
os.environ.update(FLAP_PERIODIC_RUN_DIR=str(LOCAL), FLAP_PERIODIC_NATIVE_CACHE=str(sibling(3)/'results/native'),
                  MPLCONFIGDIR=str(LOCAL/'mpl'))
sys.path.insert(0,str(old(11)))
from core import AXES,SEEDS,MODELS,R,TOL,POPS,digest,dump,aligned,V9
import core, archive
CFG=yaml.safe_load((HERE/'research.yaml').read_text())
for key in ['dataset','arm','history_initial_target','populations','historical_roster_sha256','axes','seeds','dt','history_steps','train_steps','forecast_steps','batch','tolerance']:
    assert CFG[key]==core.CFG[key]
DEV,HIST=POPS
KEY=['flight','window','axis']
MKEY=KEY+['model','seed']
TERMS=['slow','fixed','between','higher','remainder']
CROSS=[a+'_x_'+b for a,b in itertools.combinations(TERMS,2)]
METRICS=['total']+TERMS+CROSS
def strict(a,b):
    d=float(np.max(abs(np.asarray(a)-np.asarray(b))))
    assert d<=TOL['identity'],d
    return d
def anchored(pop):
    return V9/'e7'/pop
def rel(path):
    return os.path.relpath(path,HERE)
def checked(pop):
    if pop==HIST:
        assert os.getenv('V12_SCOPED')=='yes'
        try: (ROOT/'AGENTS.md').read_bytes()
        except PermissionError: pass
        else: raise RuntimeError('Missing XI read fence')
    import inputs
    native,ids,models,prov=inputs.resolve(pop)
    prior=json.loads((old(11)/'results'/pop/'inputs.json').read_text())
    assert prior['files']==prov['files']
    return native,ids,models,prov
