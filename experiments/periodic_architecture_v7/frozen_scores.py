"""Score archived and supplemental trajectories in separate directories on frozen support."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
V6 = HERE.parents[2] / "periodic-dynamics-architecture-comparison-v6/experiments/periodic_architecture_v6"
V3 = HERE.parent / "periodic_architecture_v3"
sys.path.insert(0, str(V3))
import evaluate as native
from model_data import ExplicitPredictor
from study import physical_gpu
from common import AXES

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def freeze(root=HERE, steps=100):
    records = []
    for model in ("mlp", "lstm", "transformer"):
        for arm in ("C1", "C2", "C3"):
            for seed in (17, 29, 43):
                ident = f"{model}_{arm}_{seed}_n{steps}"
                folder = root / "results/members" / ident
                stage = json.loads((folder / "stage_144.json").read_text())
                weight = folder / "best_through_144.pt"
                ck = torch.load(weight, weights_only=True, map_location="cpu")
                cfg = json.loads((folder / "config.json").read_text())
                assert stage["updates"] == 5904 and ck["epoch"] == stage["best_epoch"]
                old = pd.read_csv(HERE.parent / "periodic_architecture_v5/results/frozen_models.csv").set_index("id").loc[f"{model}_{arm}_{seed}_n25"]
                assert cfg["uuid"] == old.uuid and cfg["parameters"] == old.parameters
                for name in ("mean", "scale"):
                    np.testing.assert_array_equal(ck["state"][name], json.loads(old[name]))
                records.append(dict(id=ident, model=model, arm=arm, seed=seed, train_steps=steps,
                                    weight=str(weight.relative_to(root)), sha256=digest(weight), epoch=ck["epoch"],
                                    selection_loss=stage["best"], plateau=stage["plateau"], device=cfg["gpu"],
                                    uuid=cfg["uuid"], base=cfg["base"], normalization_sha256=old.norm_sha256))
    result = pd.DataFrame(records)
    destination = root / "results/supplemental_models.csv"
    if destination.exists():
        assert destination.read_text() == result.to_csv(index=False)
    else:
        destination.write_text(result.to_csv(index=False))
    return result

def score(pop, group, root=HERE, steps=100):
    dev = pop == "development"
    cache = V6 / "cache"
    if dev:
        source, = [p for p in cache.glob("development_replay_*") if (p/"predictions").is_dir() and (p/"results/completion.json").is_file()]
        official = source/"results"
        archives = source/"predictions"
    else:
        source = cache/"historical_holdout"
        official = V6/"results/historical_holdout"
        archives = official/"predictions"
    data = source/"native"/("validation" if dev else "test")
    ids = pd.read_parquet(data/"windows.parquet")
    pd.testing.assert_frame_equal(ids,pd.read_parquet(official/"windows.parquet"))
    assert len(ids) == (2851 if dev else 3382)
    dest = root/"results"/pop/group
    dest.mkdir(parents=True, exist_ok=True)
    if group == "supplement":
        rows = freeze(root, steps)
        archives = dest/"predictions"
        archives.mkdir(exist_ok=True)
        h = {name:np.load(data/f"h{name}.npy",mmap_mode="r") for name in ("RAW","AVG")}
        controls = np.load(data/"u.npy",mmap_mode="r")
        hashes = []
        for row in rows.itertuples():
            torch.cuda.set_device(row.device)
            assert str(torch.cuda.get_device_properties(row.device).uuid)==row.uuid
            device = torch.device("cuda",row.device)
            state = torch.load(root/row.weight,weights_only=True,map_location="cpu")["state"]
            model = ExplicitPredictor(row.model,state["mean"],state["scale"])
            model.load_state_dict(state)
            model.to(device).eval()
            hist=h["AVG" if row.arm=="C3" else "RAW"]
            origin=h["RAW" if row.arm=="C1" else "AVG"][:,-1,:6]
            chunks=[]
            with torch.inference_mode():
                for lo in range(0,len(hist),256):
                    sl=slice(lo,lo+256)
                    chunks.append(model(*(torch.tensor(x[sl],device=device) for x in (hist,controls,origin))).cpu().numpy())
            y=np.concatenate(chunks)
            assert y.shape==(len(ids),101,6) and np.isfinite(y).all()
            np.testing.assert_allclose(y[:,0],origin,atol=2e-6)
            file=archives/(row.id+".npy")
            np.save(file,y)
            hashes.append((row.id,row.sha256,digest(file)))
        pd.DataFrame(hashes,columns=["id","weight_sha256","prediction_sha256"]).to_csv(dest/"predictions.csv",index=False)
    else:
        rows=pd.read_csv(HERE.parent/"periodic_architecture_v5/results/frozen_models.csv")
        family="D" if group=="original_residual" else "C"
        rows=rows[rows.arm.str.startswith(family)]
        receipt=pd.read_csv(official/"predictions.csv").set_index("id")
        for row in rows.itertuples():
            assert digest(archives/(row.id+".npy"))==receipt.loc[row.id,"prediction_sha256"]
    pairs=list(rows[["model","seed","train_steps"]].drop_duplicates().itertuples(index=False,name=None))
    def forecast(stage,epoch,model,arm,seed,n):
        return archives/f"{model}_{arm}_{seed}_n{n}.npy"
    native.MEASURES += [("growth",i/10,(i+1)/10) for i in range(20)]
    family="D" if group=="original_residual" else "C"
    native.evaluate(family,144,member_pairs=pairs,prediction_file=forecast,native_dir=data,
                    period_file=official/"periods.parquet",destination=dest,compare_phase_ii_best=False)
    if group.startswith("original"):
        new=pd.read_parquet(dest/"flight_mse.parquet").query("scope!='growth'")
        ref=pd.read_parquet(official/family/"flight_mse.parquet")
        keys=[k for k in ref if k not in AXES]
        pd.testing.assert_frame_equal(ref.set_index(keys).sort_index(),new.set_index(keys).sort_index(),atol=2e-10,rtol=2e-8)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("population",choices=["development","historical_holdout"])
    parser.add_argument("group",choices=["original","original_residual","supplement"])
    args=parser.parse_args()
    score(args.population,args.group)
