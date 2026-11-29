"""Replay one entire interval from a real checkpoint into an isolated directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from dynamics import HERE, path


def equal(a,b):
    if isinstance(a,torch.Tensor):
        assert torch.equal(a,b)
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            equal(x,y)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            equal(a[key],b[key])
    else:
        assert a==b


def check(model,seed):
    expected=torch.load(path(model,seed,800),map_location='cpu',weights_only=True)
    with tempfile.TemporaryDirectory() as out:
        env=dict(os.environ,MISSION_V7_OUT=out)
        subprocess.run([sys.executable,str(HERE/'train.py'),f'{model}:{seed}','--resume',
                        str(path(model,seed,400)),'--stop','800'],env=env,check=True)
        got=torch.load(Path(out)/'weights'/path(model,seed,800).name,map_location='cpu',weights_only=True)
    for key in ('network','optimizer','cpu_rng','cuda_rng','sampler_rng'):
        equal(got[key],expected[key])
    for k in got['log'][-1]:
        if k!='seconds':
            equal(got['log'][-1][k],expected['log'][-1][k])
    print(f'{model} {seed} 400 -> 800 matches all tensors, RNG and losses exactly',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('seed',type=int)
    args=p.parse_args()
    check(args.model,args.seed)
