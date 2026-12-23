import os, sys, importlib.util, re
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
LOCAL=HERE/'local'
V20=HERE.parent/'mission_final_v20'
ASSET=Path('/tmp/rd-assets')
assert ROOT==Path.cwd() and not HERE.is_symlink() and __debug__
sys.path[:0]=list(map(str,[V20,ROOT/'src',ROOT]))
path=HERE.parent/'mission_cross_date/catalog.py'
spec=importlib.util.spec_from_file_location('catalog',path)
module=importlib.util.module_from_spec(spec)
src=path.read_text()
assert len(re.findall(r'^ROOT\s*=',src,re.M))==1
src,n=re.subn(r"^ROOT=Path\('[^']+'\)$",'ROOT=REPO',src,flags=re.M)
assert n==1 and path.resolve()==path
sys.modules['catalog']=module
exec(compile(src,str(path),'exec'),module.__dict__)
import fit_final, evaluation, system_identification, metrics, phase_tcn
import numpy as np, pandas as pd, torch
for m in (fit_final,evaluation,system_identification,metrics,phase_tcn):
    assert Path(m.__file__).resolve().is_relative_to(ROOT)
assert module.ROOT==ROOT
metrics.ARCH=ASSET/'traincache'
tr=fit_final.trainer
tr.HERE=LOCAL
v=fit_final.v16
seeds=(17,23,42)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def loss(err,w,start=25):
    return (err[:,start:50,:].square()*w).mean()
