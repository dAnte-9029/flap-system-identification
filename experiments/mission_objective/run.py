"""Recreate the fixed arms of round eight in a separate output directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from engine import BASE,HERE,MAIN,SEEDS


def jobs(stage):
    if stage=='A':
        return [(model,loss,'S0',False) for loss in ('L1','L2') for model in MAIN]
    if stage=='B': return [(m,'L0',s,True) for s in ('S1','S2') for m in MAIN]
    if stage=='D0': return [(m,'L0','S0',False) for m in BASE if not m.startswith('GRU')]
    if stage=='Dmatched': return [(m,'L2','S0',False) for m in BASE]
    if stage=='joint': return [(m,'L2','S2',False) for m in MAIN+BASE]
    return [('AngTanh','L2event','S2',False)]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('A','B','D0','Dmatched','joint','C3'))
    p.add_argument('--model',help='optional exact model filter for GPU sharding')
    args=p.parse_args()
    for m,loss,sc,paired in jobs(args.stage):
        if args.model and m!=args.model: continue
        command=[sys.executable,str(HERE/'engine.py')]
        if paired: command.append('--paired')
        command.extend(f'{m}:{loss}:{sc}:{seed}' for seed in SEEDS)
        subprocess.run(command,check=True)
