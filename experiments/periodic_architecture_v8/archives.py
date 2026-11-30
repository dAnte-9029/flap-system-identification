"""Read the source worktrees referenced by Phase VII without regenerating predictions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TREES = HERE.parents[2]


def tree(version):
    return TREES / f"periodic-dynamics-architecture-comparison-v{version}"


def study(version):
    return tree(version) / f"experiments/periodic_architecture_v{version}"


def population(name):
    v6 = study(6)
    if name == "development":
        source, = [p for p in (v6/"cache").glob("development_replay_*")
                   if (p/"results/completion.json").exists() and (p/"predictions").is_dir()]
        return source/"native/validation", source/"results", source/"predictions"
    assert name == "historical_holdout"
    official = v6/"results"/name
    return v6/"cache"/name/"native/test", official, official/"predictions"


def members():
    original = pd.read_csv(study(5)/"results/frozen_models.csv")
    original["path"] = [tree({"II":2,"III":3,"IV":4}[r.phase])/r.weight for r in original.itertuples()]
    extra = pd.read_csv(study(7)/"results/supplemental_models.csv")
    extra["path"] = [study(7)/w for w in extra.weight]
    return pd.concat([original.assign(extra=False),extra.assign(extra=True)],ignore_index=True)


def predictions(pop, extra):
    return study(7)/"results"/pop/"supplement/predictions" if extra else population(pop)[2]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def verify():
    rows = members()
    assert rows.id.nunique() == len(rows) == 132
    rows["verified_weight"] = [digest(p)==s for p,s in zip(rows.path,rows.sha256)]
    import torch
    by_id=rows.set_index("id")
    norm_ids=[]
    for r in rows.itertuples():
        ref=by_id.loc[f"{r.model}_{r.arm}_{r.seed}_n25"] if r.extra else by_id.loc[r.id]
        state=torch.load(r.path,map_location="cpu",weights_only=True)["state"]
        for name in ("mean","scale"):
            np.testing.assert_array_equal(state[name],json.loads(ref[name]))
        norm_ids.append(ref.norm_sha256)
    rows["verified_norm_id"]=norm_ids
    for pop in ("development","historical_holdout"):
        native,official,_ = population(pop)
        windows = pd.read_parquet(native/"windows.parquet")
        pd.testing.assert_frame_equal(windows,pd.read_parquet(official/"windows.parquet"))
        for trace in windows.trace.unique():
            with np.load(native/(trace+".npz")) as a:
                for ch in "vw":
                    mask=a["good"+ch]
                    assert np.isfinite(a["phi"+ch][mask]).all() and mask.any()
        expected = pd.concat([pd.read_csv(p/"predictions.csv") for p in
                              (official,study(7)/"results"/pop/"supplement")]).set_index("id")
        paths=[predictions(pop,r.extra)/(r.id+".npy") for r in rows.itertuples()]
        rows[pop]=[np.load(p,mmap_mode="r").shape==(len(windows),101,6)
                   and digest(p)==expected.loc[i,"prediction_sha256"] for p,i in zip(paths,rows.id)]
    rows.to_csv(HERE/"identity.csv",index=False)
    assert rows[["verified_weight","development","historical_holdout"]].all().all()


if __name__=="__main__":
    verify()
