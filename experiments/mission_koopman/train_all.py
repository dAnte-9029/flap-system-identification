"""Run independent coordinate/model tasks, with identical CPU-generated minibatch indices."""
import concurrent.futures
import os
import subprocess
import sys

from experiment import HERE, OUT


def launch(frame, kind, card):
    command = [sys.executable, str(HERE/'experiment.py'), frame, kind,'16','8','32','--device','cuda:0']
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(card),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    with (OUT/f'{frame}_{kind}.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(launch,frame,kind,card) for card,frame in enumerate(('ned','local'))
                for kind in ('nonlinear','autonomous','koopman')]
        for job in jobs:
            job.result()
