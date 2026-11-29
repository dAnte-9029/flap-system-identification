from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys

from common import HERE,OUT


def run(job):
    kind,seed,gpu=job
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    with (OUT/f'{kind}_{seed}.log').open('x') as stream:
        subprocess.run([sys.executable,str(HERE/'supplemental.py'),kind,str(seed)],env=env,
                       stdout=stream,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':
    assert (OUT/'frozen_complete.json').exists()
    jobs=[(kind,seed,(i+j)%2) for i,kind in enumerate(['nonlinear','koopman','no_consistency','no_hidden'])
          for j,seed in enumerate([17,23,42])]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(run,jobs))
