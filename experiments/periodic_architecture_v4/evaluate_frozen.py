"""Evaluate exactly the chosen own-horizon or last-144 weights on native Phase III clocks."""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from phase4 import *
# evaluate.py exists in two prior phases. Select the native flight scorer in Phase III.
sys.path.insert(0,str(V3))
from evaluate import evaluate
from inference_stats import main as summarize
from build_data import sha
from model_data import ExplicitPredictor,features,stats


def results_dir(family, selection, budget):
    if family=="C" and selection=="best":
        return V3/"results/C_144"
    return OUT/f"{family}_{selection}_{budget}"


def make_predictions(family, selection, budget):
    folder=OUT/"predictions"/f"{family}_{selection}_{budget}"
    folder.mkdir(parents=True,exist_ok=True)
    members=designs(family,(25,50,100) if family=="C" else (25,100))
    ids=pd.read_parquet(CACHE/"validation/windows.parquet")
    u=np.load(CACHE/"validation/u.npy",mmap_mode="r")
    records=[]
    for job in members:
        model,arm,seed,steps=job
        file=weight(job,selection,budget)
        ck=torch.load(file,map_location="cpu",weights_only=True)
        state=ck["state"]
        gpu=physical_gpu(model,seed)
        device=torch.device("cuda",gpu)
        torch.cuda.set_device(device)
        assert ck["epoch"]==144 if selection=="last144" else ck["epoch"]<=budget
        net=ExplicitPredictor(model,state["mean"],state["scale"])
        net.load_state_dict(state)
        net.to(device).eval()
        h,initial=features("validation",arm)
        out=folder/f"{model}_{arm}_{seed}_n{steps}.npy"
        pred=[]
        with torch.inference_mode():
            for start in range(0,len(h),256):
                sl=slice(start,start+256)
                hist,cmd,origin=[torch.tensor(a[sl],device=device) for a in (h,u,initial)]
                path=net(hist,cmd,origin)
                if start==0:
                    for n in (10,25,50):
                        torch.testing.assert_close(path[:5,:n+1],net(hist[:5],cmd[:5,:n],origin[:5]),
                                                   atol=2e-4,rtol=2e-4)
                pred.append(path.cpu().numpy())
        p=np.concatenate(pred)
        assert np.isfinite(p).all() and p.shape==(len(ids),101,6)
        np.testing.assert_allclose(p[:,0],initial,rtol=2e-6,atol=2e-6)
        np.save(out,p)
        records.append(dict(family=family,selection=selection,budget=budget,model=model,arm=arm,seed=seed,
                    train_steps=steps,epoch=ck["epoch"],selection_loss=ck["score"],weight=str(file.relative_to(ROOT)),
                    weight_sha256=sha(file),prediction_sha256=sha(out)))
    return records,folder


def check_scores(family, selection, budget):
    dest=results_dir(family,selection,budget)
    folder=V3/("results/C_144" if family=="C" else "results/D_144")
    cols=["flight","path","model","seed","train_steps","scope","start","horizon","variant"]
    axes=["vN","vE","vD","p","q","r"]
    frame=pd.read_parquet(dest/"flight_mse.parquet")
    old=pd.read_parquet(folder/"flight_mse.parquet")
    support=pd.read_csv(dest/"support.csv")
    pd.testing.assert_frame_equal(support,pd.read_csv(folder/"support.csv"))
    if family=="E" and selection=="best" and budget==144:
        frozen=frame[frame.train_steps.isin([0,25])].set_index(cols).sort_index()
        pd.testing.assert_frame_equal(frozen,old.set_index(cols).sort_index(),check_exact=False,atol=2e-10,rtol=2e-8)
    records=pd.read_csv(dest/"weights.csv")
    losses=[]
    for row in records.itertuples():
        path="C1_raw" if row.arm=="C1" else row.arm
        g=frame[(frame.variant=="moving")&(frame.scope=="full")&(frame.horizon==row.train_steps*.02)&
                (frame.model==row.model)&(frame.path==path)&(frame.seed==row.seed)&(frame.train_steps==row.train_steps)]
        assert len(g)==g.flight.nunique()==27
        scale=stats(row.arm)[1][:6].astype(float)
        replay=(g[axes].mean().to_numpy()/scale**2).mean()
        error=abs(replay-row.selection_loss)
        assert error<max(3e-5,.0015*row.selection_loss),(row.weight,error)
        losses.append(dict(model=row.model,arm=row.arm,seed=row.seed,train_steps=row.train_steps,
                           epoch=row.epoch,stored_loss=row.selection_loss,replay_loss=replay,error=error))
    pd.DataFrame(losses).to_csv(dest/"loss_replay.csv",index=False)


def run(family, selection, budget):
    if selection=="last144" and budget!=144:raise ValueError("fixed last checkpoint is epoch 144")
    if family=="C" and selection=="best":raise ValueError("use the frozen Phase III best archive")
    dest=results_dir(family,selection,budget)
    dest.mkdir(parents=True,exist_ok=True)
    records,cache=make_predictions(family,selection,budget)
    pd.DataFrame(records).to_csv(dest/"weights.csv",index=False)
    sizes=(25,50,100) if family=="C" else (25,100)
    def prediction_file(stage,epoch,m,arm,seed,n):
        return cache/f"{m}_{arm}_{seed}_n{n}.npy"
    evaluate(family,budget,training_steps=sizes,prediction_file=prediction_file,
             destination=dest,compare_phase_ii_best=False)
    check_scores(family,selection,budget)
    summarize(family,budget,training_steps=sizes,destination=dest)
    print("scored",family,selection,budget,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("family",choices=["C","E"])
    parser.add_argument("selection",choices=["best","last144"])
    parser.add_argument("budget",type=int)
    args=parser.parse_args()
    run(args.family,args.selection,args.budget)
