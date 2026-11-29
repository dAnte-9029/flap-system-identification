from pathlib import Path
import sys
import os
HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent / "periodic_architecture_v1"
sys.path.insert(0, str(LEGACY))
from common import AXES, MODELS, SEEDS, HORIZONS, ROOT, MAIN, HISTORY, TAPES, dump, mean_cycle, registry
OUT = HERE / "results"
CACHE = OUT / "cache"
ORIGINAL = MAIN / ".worktrees/periodic-dynamics-architecture-comparison-v1/experiments/periodic_architecture_v1/results"
ARMS = {"RAW": ("RAW","RAW"), "AVG": ("AVG","AVG"), "B1": ("RAW","AVG")}
FIRST = 128
EXTENSION = 16

def physical_gpu(model, seed):
    return (MODELS.index(model) + SEEDS.index(seed)) % 2

def rate(epoch):
    if epoch <= 48: return .001
    if epoch <= 80: return .0003
    if epoch <= 112: return .0001
    if epoch <= 144: return .00003
    return .00001

def plateau(scores):
    import numpy as np
    if len(scores) < FIRST: return False
    old, new = np.median(scores[-16:-8]), np.median(scores[-8:])
    best_old = min(scores[:-16])
    return bool(abs(new / old - 1) <= .01 and 1 - min(scores) / best_old <= .005)
