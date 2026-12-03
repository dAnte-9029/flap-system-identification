"""Check inherited training inputs, matrix provenance and development replay."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
V7 = HERE.parent / "periodic_architecture_v7"
sys.path.insert(0, str(V7))
import selection_check
from train_matrix import BASE
from frozen_scores import digest
from study import CACHE, rate, plateau


def data():
    receipts = pd.read_csv(HERE.parent/"periodic_architecture_v3/results/input_hashes.csv")
    frozen = {str((BASE.parent/str(r.path)).resolve()): r.sha256 for r in receipts.itertuples()}
    files = [BASE/"native/statistics.npz"]
    counts = {}
    for part in ("train","validation"):
        raw = CACHE/part
        extended = BASE/"native"/part
        windows = pd.read_parquet(raw/"windows.parquet")
        counts[part] = dict(windows=len(windows),flights=windows.flight.nunique())
        assert windows.window.is_unique
        files.extend(raw/name for name in ("windows.parquet","hRAW.npy","hAVG.npy","u.npy"))
        for ch in "vw":
            files.extend(extended/(x+ch+".npy") for x in ("length","t","AVG","RAW"))
        for view in ("RAW","AVG"):
            assert np.load(raw/("h"+view+".npy"),mmap_mode="r").shape==(len(windows),21,16)
    entries=[]
    for path in files:
        actual = digest(path)
        assert actual == frozen[str(path)], path
        entries.append((str(path), actual))
    pd.DataFrame(entries,columns=["file","phase_iii_verified_sha256"]).to_csv(OUT/"training_inputs.csv",index=False)
    (OUT/"training_support.json").write_text(json.dumps(counts,indent=2)+"\n")


def matrix():
    old = pd.read_csv(HERE.parent/"periodic_architecture_v9/identity.csv").query("arm in ['C1','C2','C3']")
    assert len(old)==108
    new = pd.read_csv(OUT/"supplemental_models.csv")
    records = []
    for table, fresh in ((old,False),(new,True)):
        for r in table.itertuples():
            source = HERE/r.weight if fresh else Path(r.path)
            rel = Path(*source.parts[source.parts.index("experiments"):])
            weight = HERE.parents[1]/rel
            assert digest(weight)==r.sha256
            ref = old.query("model==@r.model and arm==@r.arm and seed==@r.seed and train_steps==25").iloc[0]
            ck = torch.load(weight,weights_only=True,map_location="cpu")
            for name in ("mean","scale"):
                np.testing.assert_array_equal(ck["state"][name],json.loads(ref[name]))
            stage=json.loads((weight.parent/"stage_144.json").read_text())
            cfg=json.loads((weight.parent/"config.json").read_text())
            assert (stage["epoch"],stage["updates"],stage["best_epoch"])==(144,5904,r.epoch)
            assert abs(ck["score"]-stage["best"])<1e-12
            assert cfg["batch"]==256 and cfg["updates_per_epoch"]==41
            if fresh:
                curve=pd.read_csv(weight.parent/"curve.csv").query("epoch<=144")
                np.testing.assert_array_equal(curve.updates,np.arange(1,145)*41)
                np.testing.assert_allclose(curve.lr,[rate(i) for i in range(1,145)])
                assert curve.iloc[curve.validation.argmin()].epoch==r.epoch
                assert abs(curve.validation.min()-r.selection_loss)<1e-12
                assert plateau(curve.validation.to_list())==r.plateau
                assert cfg["parameters"]==ref.parameters and cfg["uuid"]==ref.uuid
            assert r.epoch==ck["epoch"]
            records.append((r.id,r.model,r.arm,r.seed,r.train_steps,r.train_steps*.02,
                "X" if fresh else ("VII" if r.extra else r.phase),144,5904,r.epoch,ck["score"] if "score" in ck else (r.selection_loss if r.extra else r.validation_loss),
                int(ref.parameters),cfg["base"],cfg["uuid"],ref.norm_sha256,str(rel),r.sha256))
    df=pd.DataFrame(records,columns=["id","architecture","configuration","seed","train_steps","training_s","phase","budget_epochs",
        "updates","selected_epoch","selection_loss","parameters","training_base","device_uuid","normalization_sha256","weight","weight_sha256"])
    assert len(df)==df.id.nunique()==135
    assert df.groupby(["architecture","configuration","seed"]).train_steps.apply(set).eq({25,50,100}).all()
    df.to_csv(OUT/"matrix_135.csv",index=False)


def replay():
    # The Phase VII checker uses the same Phase III native cache as training.
    selection_check.main(OUT,50)
    check=pd.read_csv(OUT/"validation_selection_check.csv")
    assert len(check)==27 and check.abs_difference.max()<1e-4

if __name__=="__main__":
    {"data":data,"matrix":matrix,"replay":replay}[sys.argv[1]]()
