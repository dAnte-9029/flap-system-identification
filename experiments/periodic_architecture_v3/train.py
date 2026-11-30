import argparse
import json
import time
import math
import subprocess
import numpy as np
import pandas as pd
import torch
from study import *
from model_data import ExplicitPredictor,native_loss,inputs,stats
from train_member import save

def fit(model,arm,seed,nroll,gpu,end):
    folder=member(model,arm,seed,nroll);folder.mkdir(parents=True,exist_ok=True)
    histfile=folder/"curve.csv";resume=folder/"resume.pt"
    if (folder/f"stage_{end}.json").exists():return
    assert (OUT/"data_ready.json").exists() and (OUT/"interface_check.json").exists()
    torch.cuda.set_device(gpu);torch.manual_seed(seed);torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device=torch.device("cuda",gpu)
    def load(part):return [torch.tensor(x,device=device) for x in inputs(part,arm,nroll)]
    train=load("train");val=load("validation")
    mean,scale=[torch.tensor(x,device=device) for x in stats(arm)]
    net=ExplicitPredictor(model,mean,scale).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001,fused=True)
    gen=torch.Generator(device=device).manual_seed(seed)
    batch=256;n=len(train[0]);steps=math.ceil(n/batch)
    flight=pd.read_parquet(CACHE/"validation/windows.parquet").flight.to_numpy()
    info=dict(model=model,arm=arm,seed=seed,gpu=gpu,device_name=torch.cuda.get_device_name(gpu),uuid=str(torch.cuda.get_device_properties(gpu).uuid),
              base=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip(),parameters=sum(p.numel() for p in net.parameters()),
              batch=batch,updates_per_epoch=steps,rollout_steps=nroll,selection_horizon_s=nroll*.02,selection="minimum flight-equal native own-horizon normalized MSE",dataset="velocity_rate_multistep_v1")
    initial_param=next(net.parameters()).detach().clone()
    rows=[];best=math.inf;best_epoch=0;offset=0.
    if resume.exists():
        snap=torch.load(resume,map_location=device,weights_only=True)
        net.load_state_dict(snap["state"]);opt.load_state_dict(snap["optimizer"]);gen.set_state(snap["generator"].cpu())
        rows=snap["rows"];best=snap["best"];best_epoch=snap["best_epoch"];offset=rows[-1]["seconds"]
    else:dump(folder/"config.json",info)
    static=[x[:batch].clone() for x in train]
    for _ in range(2):
        opt.zero_grad(set_to_none=True);native_loss(net,static).mean().backward()
    opt.zero_grad(set_to_none=True)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss=native_loss(net,static).mean();loss.backward()
    begin=time.monotonic()
    for epoch in range(len(rows)+1,end+1):
        opt.param_groups[0]["lr"]=rate(epoch)
        ix=torch.randperm(n,generator=gen,device=device);ix=torch.cat([ix,ix[:batch*steps-n]])
        losses=[]
        for sel in ix.split(batch):
            for buf,arr in zip(static,train):torch.index_select(arr,0,sel,out=buf)
            graph.replay();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            if not bool(torch.isfinite(loss)&torch.isfinite(norm)):raise FloatingPointError("nonfinite update")
            opt.step();losses.append(loss.item())
        with torch.no_grad():
            net.eval()
            scores=np.concatenate([native_loss(net,[x[k:k+batch] for x in val]).cpu().numpy() for k in range(0,len(flight),batch)])
            net.train()
        score=float(pd.Series(scores).groupby(flight).mean().mean())
        delta=(next(net.parameters())-initial_param).detach().abs().max().item()
        if not np.isfinite(score) or delta<=0:raise ValueError("invalid validation or update")
        rows.append(dict(epoch=epoch,updates=steps*epoch,lr=rate(epoch),training=float(np.mean(losses)),validation=score,parameter_delta=delta,seconds=offset+time.monotonic()-begin))
        def checkpoint():return dict(model=model,arm=arm,seed=seed,epoch=epoch,score=score,state=net.state_dict())
        if score<best:
            best=score;best_epoch=epoch;save(checkpoint(),folder/"best.pt")
        if epoch in (24,128,144) or epoch==end:save(checkpoint(),folder/f"epoch_{epoch}.pt")
        if epoch==128 or epoch==144:
            import shutil
            shutil.copyfile(folder/"best.pt",folder/f"best_through_{epoch}.pt")
        if epoch%16==0 or epoch==end:
            save(dict(state=net.state_dict(),optimizer=opt.state_dict(),generator=gen.get_state(),rows=rows,best=best,best_epoch=best_epoch),resume)
            pd.DataFrame(rows).to_csv(histfile,index=False)
            print(folder.name,epoch,score,flush=True)
    import shutil
    shutil.copyfile(folder/"best.pt",folder/f"best_through_{end}.pt")
    dump(folder/f"stage_{end}.json",dict(epoch=end,best=best,best_epoch=best_epoch,plateau=plateau([r["validation"] for r in rows]),updates=end*steps))
if __name__=="__main__":
    import sys
    model,arm,seed,nroll,gpu,end=sys.argv[1:]
    fit(model,arm,int(seed),int(nroll),int(gpu),int(end))
