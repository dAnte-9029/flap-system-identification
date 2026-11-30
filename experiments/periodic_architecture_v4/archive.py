"""Verify fitted members, original checkpoints, input provenance and paired development support."""
import json
import hashlib
import subprocess
import numpy as np
import pandas as pd
import torch
from phase4 import *
from build_data import sha
from study import plateau,rate


def check_sample_order(final):
    """Replay the inherited batching logic and match saved CUDA generator states."""
    records=[]
    size=len(pd.read_parquet(CACHE/"train/windows.parquet",columns=["window"]))
    for seed in SEEDS:
        gpu=physical_gpu("gru",seed)
        assert gpu==physical_gpu("tcn",seed)
        device=torch.device("cuda",gpu)
        generator=torch.Generator(device=device).manual_seed(seed)
        digest=hashlib.sha256()
        checked=0
        for epoch in range(1,final+1):
            idx=torch.randperm(size,generator=generator,device=device)
            full=torch.cat((idx,idx[:41*256-size]))
            digest.update(full.cpu().numpy().astype("<i8",copy=False).tobytes())
            if epoch not in {144,final}:continue
            for m,a,s,n in designs("E",(25,100)):
                if s!=seed:continue
                if n==25 and epoch==144:
                    resume=SOURCE/"results/members"/prior_dir(m,a,s,n).name/"resume.pt"
                elif epoch==final:
                    resume=member(m,a,s,n)/"resume.pt"
                else:continue
                state=torch.load(resume,map_location="cpu",weights_only=True)
                assert len(state["rows"])==epoch and state["rows"][-1]["updates"]==41*epoch
                assert torch.equal(state["generator"],generator.get_state()),resume
                checked+=1
            records.append(dict(seed=seed,epoch=epoch,updates=41*epoch,batch_order_sha256=digest.hexdigest(),
                                checked_generator_states=checked))
    pd.DataFrame(records).to_csv(OUT/"sampling_order.csv",index=False)


def main():
    final=json.loads((OUT/"training_done.json").read_text())["plateau_epoch"]
    check_sample_order(final)
    rows=[]; hashes=[]; curves=[]
    for epoch in sorted({144,final}):
        for job in designs("E",(25,100)):
            model,arm,seed,n=job
            folder=directory(job,epoch)
            cfg=json.loads((folder/"config.json").read_text())
            prior=json.loads((prior_dir(model,arm,seed,25)/"config.json").read_text())
            info=json.loads((folder/f"stage_{epoch}.json").read_text())
            df=pd.read_csv(folder/"curve.csv",float_precision="round_trip").iloc[:epoch]
            assert cfg["gpu"]==physical_gpu(model,seed) and cfg["uuid"]==prior["uuid"]
            assert cfg["parameters"]==prior["parameters"] and cfg["batch"]==256
            assert np.array_equal(df.epoch,np.arange(1,epoch+1)) and np.array_equal(df.updates,df.epoch*41)
            assert np.array_equal(df.lr,[rate(i) for i in df.epoch])
            assert (df.parameter_delta>0).all() and np.isfinite(df[["training","validation","seconds"]]).all().all()
            assert info["plateau"]==plateau(df.validation.tolist())
            assert epoch!=final or info["plateau"]
            selected=weight(job,"best",epoch)
            state=torch.load(selected,map_location="cpu",weights_only=True)
            assert df.validation.idxmin()+1==state["epoch"]==info["best_epoch"] and df.validation.min()==state["score"]
            common=weight(job,"last144",144)
            last=torch.load(common,map_location="cpu",weights_only=True)
            assert last["epoch"]==144 and last["score"]==df.validation.iloc[143]
            rows.append(dict(model=model,arm=arm,seed=seed,train_steps=n,train_s=n*.02,source="new" if n==100 else "Phase III",
                        budget=epoch,updates=info["updates"],parameters=cfg["parameters"],plateau=info["plateau"],gpu=cfg["gpu"],
                        uuid=cfg["uuid"],code=cfg["base"],best_epoch=state["epoch"],best_loss=state["score"],
                        best_weight=str(selected.relative_to(ROOT)),best_sha256=sha(selected),
                        last144_weight=str(common.relative_to(ROOT)),last144_sha256=sha(common),
                        training_validation_seconds=df.seconds.iloc[-1]))
            if epoch==final:
                curves.append(df.assign(model=model,arm=arm,seed=seed,train_steps=n))
                for f in sorted(folder.glob("*.pt")):
                    if f.name!="resume.pt":hashes.append(dict(path=str(f.relative_to(ROOT)),sha256=sha(f),bytes=f.stat().st_size))
    runs=pd.DataFrame(rows)
    assert runs.groupby(["model","seed"]).uuid.nunique().eq(1).all()
    assert runs.groupby(["model","budget"]).parameters.nunique().eq(1).all()
    runs.to_csv(OUT/"runs.csv",index=False)
    pd.concat(curves,ignore_index=True).to_parquet(OUT/"curves.parquet",index=False)
    pd.DataFrame(hashes).drop_duplicates("path").to_csv(OUT/"weights_sha256.csv",index=False)
    source=V3/"results/C_144"
    archive_inputs=[]
    for p in [source/name for name in ("flight_mse.parquet","statistics.parquet","seeds.parquet","primary_vD.csv","support.csv")]:
        name=str(p.relative_to(ROOT))
        blob=subprocess.check_output(["git","rev-parse",BASE+":"+name],cwd=ROOT,text=True).strip()
        assert subprocess.check_output(["git","hash-object",str(p)],text=True).strip()==blob
        archive_inputs.append(dict(path=name,sha256=sha(p),git_blob=blob))
    pd.DataFrame(archive_inputs).to_csv(OUT/"phase3_best_reference.csv",index=False)
    ev=[OUT/"C_last144_144",OUT/"E_last144_144"]+[OUT/f"E_best_{n}" for n in sorted({144,final})]
    replays=pd.concat([pd.read_csv(p/"loss_replay.csv") for p in ev])
    for p in ev:
        for r in pd.read_csv(p/"weights.csv").itertuples():
            assert sha(ROOT/r.weight)==r.weight_sha256
    dump(OUT/"verification.json",dict(new_fits=12,archived_short=12,c_last144=54,common_updates=5904,
                plateau_updates=final*41,scored_weight_records=len(replays),
                max_native_loss_replay_error=float(replays.error.max()),input_records=len(pd.read_csv(OUT/"inputs_sha256.csv")),
                eligible_flights=27,validation_windows=2851))
if __name__=="__main__":main()
