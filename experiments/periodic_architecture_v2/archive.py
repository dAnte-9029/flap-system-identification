"""Verify checkpoint selection, fixed budgets, reuse identity and all consumed data/cache hashes."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from protocol import *
from data import digest

def main():
    curve=[];runs=[];replay=[]
    stages={s:json.loads((OUT/(s+"_complete.json")).read_text())["epoch"] for s in ("A","B")}
    train=np.load(CACHE/"train/hRAW.npy",mmap_mode="r");scale=train.std((0,1),dtype=np.float64).clip(.05)[:6]
    for stage,arms in (("A",["RAW","AVG"]),("B",["B1","AVG"])):
        metric=pd.read_parquet(OUT/stage/"flight_mse.parquet").query("variant=='moving' and scope=='full' and horizon==.5")
        stop=stages[stage]
        for m in MODELS:
            for seed in SEEDS:
                for arm in arms:
                    d=OUT/"members"/f"{m}_{arm}_{seed}"
                    config=json.loads((d/"config.json").read_text())
                    assert config["gpu"]==physical_gpu(m,seed)
                    log=pd.read_csv(d/"curve.csv",float_precision="round_trip").iloc[:stop]
                    assert np.array_equal(log.epoch,np.arange(1,stop+1))
                    assert np.array_equal(log.updates,41*log.epoch) and np.array_equal(log.lr,[rate(e) for e in log.epoch])
                    assert plateau(log.validation.to_list())
                    best=d/f"best_through_{stop}.pt"
                    ck=torch.load(best,map_location="cpu",weights_only=True)
                    epoch=int(log.validation.idxmin()+1)
                    assert ck["epoch"]==epoch and ck["score"]==log.validation.min()
                    assert (log.parameter_delta>0).all()
                    label="B2" if stage=="B" and arm=="AVG" else arm
                    cells=metric[(metric.model==m)&(metric.seed==seed)&(metric.path==label)]
                    assert len(cells)==27
                    measured=float((cells[AXES].mean().to_numpy()/scale**2).mean())
                    delta=abs(measured-ck["score"])
                    if delta>max(2e-5,.001*ck["score"]):raise ValueError((m,arm,seed,"frozen/native loss mismatch",ck["score"],measured))
                    replay.append(dict(stage=stage,model=m,arm=label,seed=seed,stored=ck["score"],native_replay=measured,delta=delta))
                    scores=log.validation.to_numpy()
                    runs.append(dict(stage=stage,arm=label,model=m,seed=seed,gpu=config["gpu"],uuid=config["uuid"],epoch=stop,best_epoch=epoch,
                                best=ck["score"],steps=41*stop,params=config["parameters"],recent_median_drift=np.median(scores[-8:])/np.median(scores[-16:-8])-1,
                                recent_best_gain=1-min(scores)/min(scores[:-16]),weight=str(best.relative_to(HERE)),sha256=digest(best),code=config["base"]))
                    if stage=="A" or arm=="B1":
                        curve.append(log.assign(model=m,arm=arm,seed=seed,gpu=config["gpu"]))
                    elif stop>stages["A"]:
                        curve.append(log[log.epoch>stages["A"]].assign(model=m,arm=arm,seed=seed,gpu=config["gpu"]))
    run=pd.DataFrame(runs)
    assert run.groupby(["model","seed"]).gpu.nunique().eq(1).all()
    if stages["A"]==stages["B"]:
        pivot=run.pivot_table(index=["model","seed"],columns=["stage","arm"],values="sha256",aggfunc="first")
        assert (pivot["A","AVG"]==pivot["B","B2"]).all()
    run.to_csv(OUT/"runs.csv",index=False)
    pd.concat(curve,ignore_index=True).to_parquet(OUT/"curves.parquet",index=False)
    pd.DataFrame(replay).to_csv(OUT/"frozen_loss_replay.csv",index=False)
    sources=[]
    def track(role,p,base):
        sources.append(dict(role=role,path=str(p.relative_to(base)),bytes=p.stat().st_size,sha256=digest(p)))
    for p in sorted((ORIGINAL/"predictions").glob("*.npy")):track("Phase I scored prediction",p,ORIGINAL)
    track("Phase I score equivalence",LEGACY/"results/flight_mse.parquet",ROOT)
    for m in MODELS:track("Phase I interface check",LEGACY/"results/members"/f"{m}_AVG_17/best.pt",ROOT)
    for stage in ("A","B","A24"):
        for p in sorted((OUT/"predictions"/stage).glob("*.npy")):track("Phase II frozen prediction",p,HERE)
    for split in ("train","validation"):track("derived native-clock support",OUT/(split+"_history_support.parquet"),HERE)
    pd.DataFrame(sources).to_csv(OUT/"evaluation_inputs_sha256.csv",index=False)
    print("checked",len(run),"stage members;",len(sources),"evaluation inputs; max native loss replay error",max(r["delta"] for r in replay))
if __name__=="__main__":main()
