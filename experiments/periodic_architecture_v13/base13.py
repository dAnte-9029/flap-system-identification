from pathlib import Path
import sys, os
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'periodic_architecture_v12'))
import setup12 as s
from setup12 import *
HERE=D
RES=D/'results'
LOCAL=D/'cache'
s.LOCAL=LOCAL
s.RES=RES
os.environ.update(FLAP_PERIODIC_RUN_DIR=str(LOCAL),MPLCONFIGDIR=str(LOCAL/'mpl'))
import variants, projection, paired, coefficients, inputs, study, model_data, torch
from variants import forecast,batches,state_hash
assert study.OUT==LOCAL
LEAD=['tcn','transformer']
POOL=['PoolH','PoolR','PoolBoth']
ADD=['Current','Mean','Separate']
def native():
    projection.native_check(DEV)
    coefficients.load_coeff(DEV,'old')
