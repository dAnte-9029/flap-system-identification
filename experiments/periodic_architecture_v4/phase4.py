"""Paths, frozen designs and archived checkpoint identities for the Phase IV comparison."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V3 = HERE.parent / "periodic_architecture_v3"
SOURCE = Path(os.environ.get("FLAP_PHASE3_WORKTREE", ROOT.parent / "periodic-dynamics-architecture-comparison-v3")) / "experiments" / V3.name
OUT = HERE / "results"
os.environ["FLAP_PERIODIC_RUN_DIR"] = str(OUT)
os.environ["FLAP_PERIODIC_NATIVE_CACHE"] = str(SOURCE / "results/native")
sys.path.insert(0, str(V3))
from study import CACHE, EXT, MODELS, SEEDS, V2, original, member, physical_gpu, dump

BASE = "e94879f3bd458740057c5d7cdf455072f59a9117"


def designs(family, steps):
    arms = ("C1", "C2", "C3") if family == "C" else ("D1", "D2")
    return [(m, a, s, n) for s in SEEDS for m in MODELS for a in arms for n in steps]


def prior_dir(model, arm, seed, n):
    if arm.startswith("C") and n == 25:
        return original(model, arm, seed)
    return V3 / "results/members" / f"{model}_{arm}_{seed}_n{n}"


def directory(job, budget=144):
    m,a,s,n = job
    if a.startswith("D") and (n==100 or budget>144):
        return member(m,a,s,n)
    return prior_dir(m,a,s,n)


def weight(job, selection, budget):
    folder = directory(job, budget)
    return folder / ("epoch_144.pt" if selection=="last144" else f"best_through_{budget}.pt")
