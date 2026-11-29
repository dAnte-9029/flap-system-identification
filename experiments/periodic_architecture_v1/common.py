from pathlib import Path
import json
import os
import hashlib
import yaml
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MAIN = Path(os.environ.get("FLAP_DATA_ROOT", "/home/zn/flap-system-identification"))
OUT = ROOT / "experiments/periodic_architecture_v1/results"
CACHE = OUT / "cache"
HISTORY = MAIN / "outputs/history_slow_fast_20261119_cache"
TAPES = MAIN / "outputs/controlled_slow_fast_20261119_tapes"
AXES = ["vN","vE","vD","p","q","r"]
MODELS = ["mlp","gru","lstm","tcn","transformer"]
TASKS = ["RAW","AVG"]
SEEDS = [17,29,43]
HORIZONS = [.2,.5,1.,2.]
DT = .02

def registry(family):
    reg = yaml.safe_load((ROOT / f"configs/data/{family}_dataset_registry.yaml").read_text())
    key = reg["default_dataset_id"]
    record = reg["datasets"][key]
    manifest = MAIN / record["manifest_path"]
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != record["manifest_sha256"]:
        raise ValueError(f"Unexpected manifest for {key}")
    return key, manifest.parent

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n")

def mean_cycle(t, x, left):
    """Exact trapezoidal mean of a native trace, clipped at the causal left edge."""
    x = np.asarray(x, dtype=float)
    span = t-left
    j = (t.searchsorted(left,side="right")-1).clip(0,len(t)-2)
    d = (left-t[j]).clip(0,t[j+1]-t[j])
    prefix = np.vstack([np.zeros(x.shape[1]),np.cumsum(np.diff(t)[:,None]*(x[:-1]+x[1:])*.5,axis=0)])
    lower = prefix[j] + d[:,None]*(x[j]+(.5*d/np.diff(t)[j])[:,None]*(x[j+1]-x[j]))
    out = (prefix-lower)/np.maximum(span,1.e-12)[:,None]
    out[(left<t[0]) | (span<=0)] = np.nan
    return out

def ranges(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return list(zip(edges[::2],edges[1::2]))
