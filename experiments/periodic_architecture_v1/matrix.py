"""Run one paired task column after the seed-17 workflow gate; preserve completed fits."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from common import MODELS,SEEDS,TASKS,OUT

def main():
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=TASKS);p.add_argument("gpu",type=int);a=p.parse_args()
    gate=json.loads((OUT/"pilot/evaluation_check.json").read_text())
    assert gate["members"]==2 and gate["max_same_operator_identity_error"]<2e-6
    script=Path(__file__).resolve().parent
    for seed in SEEDS:
        for model in MODELS:
            name=f"{model}_{a.task}_{seed}";directory=OUT/"members"/name
            if (directory/"complete.json").exists() and (OUT/"predictions"/(name+".npy")).exists():continue
            with (OUT/(name+".log")).open("a") as f:
                for entry,device in (("train_member.py",str(a.gpu)),("predict.py",f"cuda:{a.gpu}")):
                    subprocess.run([sys.executable,"-u",str(script/entry),model,a.task,str(seed),device],stdout=f,stderr=subprocess.STDOUT,check=True)
            print(name,"complete",flush=True)
if __name__=="__main__":main()
