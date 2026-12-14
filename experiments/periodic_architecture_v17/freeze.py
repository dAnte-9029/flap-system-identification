"""Read pinned V10 tables only and freeze all new common-budget checkpoints."""
import itertools
import json
import subprocess
import torch
import yaml
from run import HERE, OUT, MODELS, SEEDS, np, pd, physical_gpu
from protocol import rate
from build_data import sha

RESULT = HERE/"results"
ARCHIVE = OUT/"v10"
CFG = yaml.safe_load((HERE/"research.yaml").read_text())
POPS = ("development", "historical_holdout")


def extract(name):
    path = ARCHIVE/name
    path.parent.mkdir(exist_ok=True, parents=True)
    data = subprocess.check_output(["git", "show", CFG["archive"]+":experiments/periodic_architecture_v10/results/"+name], cwd=HERE)
    if path.exists():
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)
    return path


def table(pop):
    assert pop in POPS
    for file in ("flight_seed_axis_mse.parquet", "performance_and_ranks.csv", "supplement/support.csv"):
        extract(f"{pop}/{file}")


def selected(arm, model, seed, old, norms):
    key = f"{model}_{arm}_{seed}"
    folder = OUT/"members"/f"{key}_n75"
    stage = json.loads((folder/"stage_144.json").read_text())
    cfg = json.loads((folder/"config.json").read_text())
    curve = pd.read_csv(folder/"curve.csv", float_precision="round_trip")
    assert curve.epoch.tolist() == list(range(1,145))
    assert (curve.updates == curve.epoch*41).all() and (curve.lr == curve.epoch.map(rate)).all()
    assert (curve.parameter_delta > 0).all() and np.isfinite(curve).all().all()
    assert stage["updates"] == 5904 and stage["epoch"] == 144
    assert cfg["rollout_steps"] == 75 and cfg["selection_horizon_s"] == 1.5
    assert cfg["batch"] == 256 and cfg["gpu"] == physical_gpu(model,seed)
    file = folder/"best_through_144.pt"
    ck = torch.load(file, map_location="cpu", weights_only=True)
    assert (ck["model"], ck["arm"], ck["seed"]) == (model,arm,seed)
    assert ck["epoch"] == stage["best_epoch"] == curve.validation.idxmin()+1
    assert ck["score"] == stage["best"] == curve.validation.min()
    prior = old.loc[key+"_n25"]
    norm = norms.loc[key+"_n25"]
    assert cfg["parameters"] == prior.parameters and cfg["uuid"] == prior.device_uuid
    for name in ("mean", "scale"):
        np.testing.assert_array_equal(ck["state"][name], json.loads(norm[name]))
    return dict(id=folder.name, architecture=model, configuration=arm, seed=seed, train_steps=75,
                training_s=1.5, phase="XVII", budget_epochs=144, updates=5904,
                selected_epoch=ck["epoch"], selection_loss=ck["score"], parameters=cfg["parameters"],
                training_base=cfg["base"], device_uuid=cfg["uuid"], normalization_sha256=prior.normalization_sha256,
                weight=str(file.relative_to(HERE.parents[1])), weight_sha256=sha(file))


def freeze():
    RESULT.mkdir(exist_ok=True)
    old = pd.read_csv(extract("matrix_135.csv"), float_precision="round_trip").set_index("id")
    norms = pd.read_csv(HERE.parent/"periodic_architecture_v5/results/frozen_models.csv").set_index("id")
    rows = [selected(a,m,s,old,norms) for a,m,s in itertools.product(("C2","C1","C3"),MODELS,SEEDS)]
    matrix = pd.concat([old.reset_index(),pd.DataFrame(rows)],ignore_index=True)
    assert len(matrix) == matrix.id.nunique() == 180
    assert set(matrix.id) == {f"{m}_{a}_{s}_n{k}" for m,a,s,k in itertools.product(
        MODELS,("C1","C2","C3"),SEEDS,(25,50,75,100))}
    assert set(matrix.id) == {f"{r.architecture}_{r.configuration}_{r.seed}_n{r.train_steps}" for r in matrix.itertuples()}
    assert (matrix.updates==5904).all() and (matrix.budget_epochs==144).all()
    dest = RESULT/"matrix_180.csv"
    if dest.exists():
        assert dest.read_text() == matrix.to_csv(index=False)
    else:
        matrix.to_csv(dest,index=False)


if __name__ == "__main__":
    freeze()
    table(POPS[0])
