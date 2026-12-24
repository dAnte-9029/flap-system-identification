import os
import sys
import json
from pathlib import Path
from hashlib import sha256
from subprocess import check_output

for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[key]='1'
assert __debug__ and os.getenv('CUDA_VISIBLE_DEVICES')==''
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
parent=here.with_name('mission_p1_horizon_1b')
sys.path.insert(0,str(parent))
import assets, model, score
cfg=json.loads((here/'config.json').read_text())
for line in (here/'plan.sha256').read_text().splitlines():
    digest,name=line.split()
    assert sha256((here/name).read_bytes()).hexdigest()==digest
for name in ['seed','draws','ridge','rbf']:
    assert cfg[name]==assets.config[name]
for name in ['assets.py','model.py','config.json','score.py','coverage.csv','risk.csv']:
    path='experiments/'+parent.name+'/'+name
    assert (parent/name).read_bytes()==check_output(['git','show',cfg['parent']+':'+path])
old=assets.root/'outputs/mission-p1-horizon-1b/local'
local=assets.root/'outputs/mission-p1-horizon-1c/local'
pq=['p','q']
xy=['vx','vy']
reuse={e+'_'+case+'_'+a:labels for e,case,arms,labels in [
    ('ridge','main',['BR','BLHR','BL','BH','BLH'],model.axes),
    ('rbf','main',['BR','BLHR','BL','BH','BLH'],model.axes),
    ('ridge','held',['BL','BLH'],pq)] for a in arms}

def data():
    m=pd.read_csv(old/'selected.csv')
    with np.load(local/'support.npz') as z:
        return m,z['y'],z['u'],z['past'],z['angle']
