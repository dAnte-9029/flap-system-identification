"""Adapted from history_slow_fast_v1/train.py. Fixed paired shuffle, CUDA graph and AdamW."""
import argparse
import json
import math
import subprocess
import time
import torch
import pandas as pd
import numpy as np
from model import Predictor
from common import CACHE,OUT,ROOT,MODELS,TASKS,SEEDS,dump

EPOCHS=24
BATCH=256
def save(obj,path):
    tmp=path.with_suffix(".tmp");torch.save(obj,tmp);tmp.replace(path)

def read(split,task):
    folder=CACHE/split
    keys=["h"+task,"u","tv","mv",task+"v","tw","mw",task+"w"]
    def load(k):
        a=np.load(folder/(k+".npy"))
        if k=="u":a=a[:,:25].copy()
        return torch.from_numpy(a).cuda()
    return [load(k) for k in keys]

def loss_items(net,data):
    h,u,*targets=data
    path=net(h,u)
    score=0.
    for ch,(t,mask,y) in enumerate((targets[:3],targets[3:])):
        pos=(t*50).clamp(0,25)
        left=pos.long().clamp_max(24)
        idx=left[:,:,None].expand(-1,-1,3)
        series=path[:,:,3*ch:3*ch+3]
        pred=torch.lerp(series.gather(1,idx),series.gather(1,idx+1),(pos-left)[:,:,None])
        sq=((pred-y)/net.scale[3*ch:3*ch+3]).square().mean(-1)
        score=score+(sq*mask).sum(1)/mask.sum(1)
    return score*.5

def run(model,task,seed,gpu):
    root=OUT/"members"/f"{model}_{task}_{seed}"
    root.mkdir(parents=True,exist_ok=True)
    if (root/"complete.json").exists():return
    if not (OUT/"diagnostic_harmonics.csv").exists():raise RuntimeError("Data diagnostic incomplete")
    torch.cuda.set_device(gpu);torch.manual_seed(seed);torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    train=read("train",task);val=read("validation",task)
    stats=np.load(CACHE/"train"/"hRAW.npy",mmap_mode="r")
    mean=torch.tensor(stats.mean((0,1),dtype=np.float64),device="cuda",dtype=torch.float)
    scale=torch.tensor(stats.std((0,1),dtype=np.float64).clip(.05),device="cuda",dtype=torch.float)
    net=Predictor(model,mean,scale).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001,fused=True)
    gen=torch.Generator(device="cuda").manual_seed(seed)
    n=len(train[0]); nsteps=math.ceil(n/BATCH); total=nsteps*EPOCHS
    flight=pd.read_parquet(CACHE/"validation"/"windows.parquet").flight
    cfg=dict(model=model,task=task,seed=seed,base=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
             dataset="velocity_rate_multistep_v1",ntrain=n,nvalidation=len(flight),batch=BATCH,epochs=EPOCHS,updates=total,
             parameters=sum(p.numel() for p in net.parameters()),gpu=gpu,device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    dump(root/"config.json",cfg)
    print(root.name,cfg["parameters"],total,flush=True)
    static=[x[:BATCH].clone() for x in train]
    for _ in range(2):
        opt.zero_grad(set_to_none=True);loss_items(net,static).mean().backward()
    opt.zero_grad(set_to_none=True)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss=loss_items(net,static).mean()
        loss.backward()
    tracked=next(net.parameters());init=tracked.detach().clone()
    best=math.inf;begin=time.monotonic();rows=[]
    for epoch in range(1,EPOCHS+1):
        ix=torch.randperm(n,device="cuda",generator=gen)
        ix=torch.cat([ix,ix[:BATCH*nsteps-n]])
        losses=[]
        for j,sel in enumerate(ix.split(BATCH)):
            step=(epoch-1)*nsteps+j+1
            for buf,arr in zip(static,train):torch.index_select(arr,0,sel,out=buf)
            graph.replay()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            if not bool(torch.isfinite(loss)&torch.isfinite(norm)):raise ValueError(f"nonfinite step {step}")
            opt.param_groups[0]["lr"]=.001*(.55+.45*math.cos(math.pi*(step-1)/total))
            opt.step();losses.append(loss.item())
        with torch.no_grad():
            net.eval()
            scores=np.concatenate([loss_items(net,[x[k:k+BATCH] for x in val]).cpu().numpy() for k in range(0,len(flight),BATCH)])
            net.train()
        score=float(pd.Series(scores).groupby(flight.to_numpy()).mean().mean())
        delta=(tracked-init).abs().max().item()
        if not np.isfinite(score) or not delta>0:raise ValueError("invalid validation or no update")
        row=dict(epoch=epoch,updates=step,train=float(np.mean(losses)),validation=score,parameter_delta=delta,elapsed_s=time.monotonic()-begin)
        rows.append(row);pd.DataFrame(rows).to_csv(root/"epochs.csv",index=False)
        if score<best:
            best=score;save(dict(config=cfg,state=net.state_dict(),epoch=epoch,score=score),root/"best.pt")
        if epoch in (1,8,16,24):print(root.name,row,flush=True)
    save(dict(config=cfg,state=net.state_dict(),epoch=epoch,score=score),root/"last.pt")
    dump(root/"complete.json",dict(steps=step,best=best,best_epoch=int(np.argmin([r["validation"] for r in rows])+1),seconds=time.monotonic()-begin))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=MODELS);p.add_argument("task",choices=TASKS)
    p.add_argument("seed",type=int,choices=SEEDS);p.add_argument("gpu",type=int)
    a=p.parse_args();run(a.model,a.task,a.seed,a.gpu)
