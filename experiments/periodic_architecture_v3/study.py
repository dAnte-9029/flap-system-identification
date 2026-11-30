from pathlib import Path
import json
import os
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
V2=HERE.parent/"periodic_architecture_v2"
sys.path.insert(0,str(V2))
from protocol import MAIN, ROOT, AXES, SEEDS, HORIZONS, physical_gpu, rate, plateau, dump
OLD=MAIN/".worktrees/periodic-dynamics-architecture-comparison-v2/experiments/periodic_architecture_v2"
CACHE=OLD/"results/cache"
OUT=Path(os.environ.get("FLAP_PERIODIC_RUN_DIR", HERE/"results"))
EXT=Path(os.environ.get("FLAP_PERIODIC_NATIVE_CACHE", OUT/"native"))
MODELS=("gru","tcn")
MAPPING={"C1":"RAW","C2":"B1","C3":"AVG"}
TARGET={"C1":"RAW","C2":"AVG","C3":"AVG","D1":"AVG","D2":"AVG"}
HISTORY={"C1":"RAW","C2":"RAW","C3":"AVG","D1":"AVG","D2":"AVG"}
def member(m,arm,seed,steps):
    return OUT/"members"/f"{m}_{arm}_{seed}_n{steps}"
def original(m,arm,seed):
    return V2/"results/members"/f"{m}_{MAPPING[arm]}_{seed}"
def snapshot(m,arm,seed,steps,epoch):
    folder=original(m,arm,seed) if arm in MAPPING and steps==25 and epoch==144 else member(m,arm,seed,steps)
    return folder/f"best_through_{epoch}.pt"
def jobs(stage):
    if stage=="C":
        return [(m,arm,s,n) for s in SEEDS for n in (100,50) for m in MODELS for arm in MAPPING]
    return [(m,arm,s,25) for s in SEEDS for m in MODELS for arm in ("D1","D2")]
def reused():
    return [(m,arm,s,25) for s in SEEDS for m in MODELS for arm in MAPPING]
