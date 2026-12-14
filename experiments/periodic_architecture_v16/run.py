"""Run from the V16 experiment directory with the project interpreter."""
import os
import sys
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent
os.chdir(here)
tmp = here/'cache'
tmp.mkdir(exist_ok=True)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',TMPDIR=str(tmp),
                  MPLCONFIGDIR=str(tmp/'mpl'),FLAP_PERIODIC_RUN_DIR=str(tmp),
                  PYTHONDONTWRITEBYTECODE='1')
assert __debug__ and sys.executable=='/home/zn/anaconda3/envs/flap-train-gpu/bin/python'
steps = ['tables','development','history','statistics','verify','paper']
step, = sys.argv[1:]
assert step in steps+['all']
subprocess.run(['sha256sum','-c','results/design.sha256'],check=True)


def launch(*args):
    subprocess.run([sys.executable,'-Bu',*args],check=True)


if step=='all':
    for s in steps:
        launch('run.py',s)
elif step=='history':
    from inventory import stage
    stage('historical_holdout')
    launch('fence.py')
elif step=='development':
    from inventory import stage
    stage(step)
    launch('native.py',step)
elif step=='tables':
    from paired import *
    for pop in pops:
        tables(pop)
        analyze(pop,True)
elif step=='statistics':
    from paired import *
    pd.concat([analyze(p) for p in pops]).to_csv(O/'hypotheses.csv',index=False)
elif step=='verify':
    launch('verify.py')
else:
    launch('paper/plot.py')
