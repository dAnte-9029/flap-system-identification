"""Verify selected weights, shuffle/GPU contract, native validation scores and measured fit times."""
import json
import torch
import pandas as pd
from study import *
from build_data import sha
def main():
    outputs=[];weights=[];curves=[]
    base_mean=np.load(EXT/"statistics.npz")["scale"][:6].astype(float)
    for stage in ("C","D"):
        final=json.loads((OUT/(stage+"_done.json")).read_text())["epoch"]
        members=jobs(stage)+(reused() if stage=="C" else [])
        for epoch in sorted({144,final}):
            folder=OUT/f"{stage}_{epoch}"
            flights=pd.read_parquet(folder/"flight_mse.parquet")
            for m,arm,s,n in members:
                file=snapshot(m,arm,s,n,epoch);d=file.parent
                ck=torch.load(file,map_location="cpu",weights_only=True)
                stageinfo=json.loads((d/f"stage_{epoch}.json").read_text());cfg=json.loads((d/"config.json").read_text())
                assert cfg["gpu"]==physical_gpu(m,s) and cfg["updates_per_epoch"]==41
                df=pd.read_csv(d/"curve.csv",float_precision="round_trip").iloc[:epoch]
                assert np.array_equal(df.epoch,np.arange(1,epoch+1)) and np.array_equal(df.updates,41*df.epoch)
                assert np.array_equal(df.lr,[rate(e) for e in df.epoch])
                assert df.validation.idxmin()+1==ck["epoch"]==stageinfo["best_epoch"]
                assert ck["score"]==df.validation.min()==stageinfo["best"]
                assert plateau(df.validation.to_list())==stageinfo["plateau"]
                if epoch==final:assert stageinfo["plateau"]
                role="C1_raw" if arm=="C1" else arm
                g=flights[(flights.model==m)&(flights.seed==s)&(flights.path==role)&(flights.train_steps==n)&(flights.variant=="moving")&(flights.scope=="full")&(flights.horizon==n*.02)]
                assert g.flight.nunique()==len(g)==27
                replay=(g[AXES].mean().to_numpy()/base_mean**2).mean()
                delta=abs(replay-ck["score"])
                assert delta<max(3e-5,.0015*ck["score"]),(m,arm,s,n,replay,ck["score"])
                outputs.append(dict(stage=stage,model=m,arm=arm,seed=s,train_steps=n,train_s=n*.02,budget_epoch=epoch,updates=41*epoch,plateau=stageinfo["plateau"],params=cfg["parameters"],selected_epoch=ck["epoch"],loss=ck["score"],replay=replay,replay_error=delta,fit_validation_seconds=df.seconds.iloc[-1],device_index=cfg["gpu"],uuid=cfg["uuid"],weight=str(file.relative_to(ROOT)),sha256=sha(file),code=cfg["base"]))
                if epoch==final:
                    curves.append(df.assign(stage=stage,model=m,arm=arm,seed=s,train_steps=n))
                    for p in sorted(d.glob("*.pt")):
                        if p.name!="resume.pt":weights.append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p),bytes=p.stat().st_size))
    runs=pd.DataFrame(outputs);assert runs.groupby(["model","seed"]).uuid.nunique().eq(1).all()
    assert runs.groupby(["stage","model","train_steps"])["params"].nunique().eq(1).all()
    runs.to_csv(OUT/"runs.csv",index=False)
    pd.concat(curves,ignore_index=True).to_parquet(OUT/"curves.parquet",index=False)
    pd.DataFrame(weights).drop_duplicates("path").to_csv(OUT/"weights_sha256.csv",index=False)
    print("member checkpoints checked",len(outputs),"native loss max abs difference",runs.replay_error.max(),flush=True)
if __name__=="__main__":main()
