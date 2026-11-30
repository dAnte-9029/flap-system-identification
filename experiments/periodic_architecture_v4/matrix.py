"""Use the unchanged Phase III fitter, paired device allocation and plateau extensions."""
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import subprocess
import sys
import torch
from phase4 import *
from build_data import sha


def prepare_short(job):
    m,a,s,n=job
    dest=member(*job)
    if (dest/"resume.pt").exists():return
    old=prior_dir(*job)
    restore=SOURCE/"results/members"/old.name/"resume.pt"
    ck=torch.load(restore,map_location="cpu",weights_only=True)
    last=torch.load(old/"epoch_144.pt",map_location="cpu",weights_only=True)
    assert len(ck["rows"])==144 and ck["rows"][-1]["updates"]==5904
    assert ck["optimizer"]["state"] and ck["generator"].numel()>0
    assert ck["best"]==json.loads((old/"stage_144.json").read_text())["best"]
    for k,val in last["state"].items():torch.testing.assert_close(ck["state"][k],val,atol=0,rtol=0)
    dest.mkdir(parents=True,exist_ok=True)
    for name in ("config.json","curve.csv","best.pt","best_through_144.pt","epoch_144.pt","stage_144.json"):
        shutil.copyfile(old/name,dest/name)
    shutil.copyfile(restore,dest/"resume.pt")
    dump(dest/"continuation.json",dict(path=str(restore),sha256=sha(restore),epoch=144))


def worker(gpu,end):
    for job in designs("E",(100,) if end==144 else (100,25)):
        m,a,s,n=job
        if physical_gpu(m,s)!=gpu or (directory(job,end)/f"stage_{end}.json").exists():continue
        if n==25:prepare_short(job)
        log=OUT/"workers"/f"{m}_{a}_{s}_n{n}.log"
        log.parent.mkdir(exist_ok=True)
        with log.open("a") as dst:
            subprocess.run([sys.executable,"-u",str(V3/"train.py"),m,a,str(s),str(n),str(gpu),str(end)],
                           env=os.environ,stdout=dst,stderr=subprocess.STDOUT,check=True)


def main():
    end=144
    while True:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda gpu:worker(gpu,end),[0,1]))
        pending=[]
        for job in designs("E",(25,100)):
            info=json.loads((directory(job,end)/f"stage_{end}.json").read_text())
            if not info["plateau"]:pending.append(job)
        print(end,"nonplateau",pending,flush=True)
        if not pending:break
        end+=16
    dump(OUT/"training_done.json",dict(common_epoch=144,plateau_epoch=end,updates=end*41,new=12,reused=12))
if __name__=="__main__":main()
