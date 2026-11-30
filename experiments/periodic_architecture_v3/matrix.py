import concurrent.futures
import json
import shutil
import subprocess
import sys
import torch
from study import *
from build_data import sha

def seed_continuation(m,arm,s):
    new=member(m,arm,s,25);new.mkdir(exist_ok=True,parents=True)
    if (new/"resume.pt").exists():return
    old=original(m,arm,s)
    resume=OLD/old.relative_to(V2)/"resume.pt"
    ck=torch.load(resume,weights_only=True,map_location="cpu")
    end=torch.load(old/"epoch_144.pt",weights_only=True,map_location="cpu")
    assert len(ck["rows"])==144 and ck["rows"][-1]["updates"]==5904
    for k,x in end["state"].items():torch.testing.assert_close(ck["state"][k],x,atol=0,rtol=0)
    assert ck["best"]==json.loads((old/"stage_144.json").read_text())["best"]
    for f in ("best.pt","config.json","curve.csv","best_through_144.pt","stage_144.json"):
        shutil.copyfile(old/f,new/f)
    shutil.copyfile(resume,new/"resume.pt")
    dump(new/"continuation.json",dict(source=str(resume),sha256=sha(resume),verified_epoch=144))
def worker(stage,gpu,end):
    todo=jobs(stage)
    if stage=="C" and end>144:todo=todo+reused()
    logs=OUT/"worker_logs";logs.mkdir(exist_ok=True)
    for m,arm,s,n in todo:
        if physical_gpu(m,s)!=gpu:continue
        if (member(m,arm,s,n)/f"stage_{end}.json").is_file():continue
        if n==25 and arm in MAPPING:seed_continuation(m,arm,s)
        with (logs/f"{m}_{arm}_{s}_{n}.log").open("a") as f:
            subprocess.run([sys.executable,"-u",str(HERE/"train.py"),m,arm,str(s),str(n),str(gpu),str(end)],check=True,stdout=f,stderr=subprocess.STDOUT)
def launch():
    for stage in ("C","D"):
        if (OUT/(stage+"_done.json")).exists():continue
        end=144
        while True:
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                tasks=[pool.submit(worker,stage,i,end) for i in (0,1)]
                for task in tasks:task.result()
            alljobs=jobs(stage)+(reused() if stage=="C" else [])
            pending=[]
            for m,arm,s,n in alljobs:
                folder=snapshot(m,arm,s,n,end).parent
                if not json.loads((folder/f"stage_{end}.json").read_text())["plateau"]:pending.append([m,arm,s,n])
            print(stage,end,len(alljobs)-len(pending),"/",len(alljobs),pending,flush=True)
            if not pending:break
            end+=16
        dump(OUT/(stage+"_done.json"),dict(epoch=end,steps=end*41,members=len(alljobs),new_training=len(jobs(stage))))
if __name__=="__main__":launch()
