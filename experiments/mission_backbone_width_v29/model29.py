from pathlib import Path
from copy import deepcopy
from functools import lru_cache
import sys

root = Path(__file__).resolve().parent
v28 = root.parent / "mission_velocity_history_v28"
sys.path.insert(0, str(v28))
import model28 as prev
from model28 import (
    Data, SEEDS, checkpoint, encode, hashlib, net, nn, np, old, pd, physical,
    prefix, raw, torch, v16, wrapper, m,
)
import baselines

assert Path(baselines.__file__).parent == root.parent / "mission_objective"
prev.L = old.trees / "mission-velocity-history-v28/experiments" / v28.name / "local"
L = root / "local"
L.mkdir(exist_ok=True)
prior = ["F", "B-V24"]
narrow = ["F-32", "B-V24-32"]
counts = dict(zip(prior + narrow, [127669, 104629, 90709, 67669]))


@lru_cache(maxsize=3)
def initial_w(seed):
    # Replay build_arm("wide") including the original baseline RNG draws.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        base = v16.build(v16.AB_PHASE).baseline
        t = base.base
        t.project = nn.Linear(27, 32)
        t.phase = nn.Linear(4, 32, bias=False)
        nn.init.zeros_(t.phase.weight)
        t.layers = nn.Sequential(*(baselines.CausalBlock(32, d) for d in (1, 2, 4, 8, 16)))
        t.output = nn.Linear(32, 8)
        return base


def template(name, seed, f0):
    assert name in narrow
    if name == "F-32":
        return net.Forecast("M14M10_T3", seed, f0)
    return prev.Candidate("B-V24", seed, f0)


def candidate(name, seed, f0):
    model = template(name, seed, f0)
    model.base = deepcopy(initial_w(seed))
    return model


def path(n, s):
    return L / f"{n}_{s}.pt" if n in narrow else prev.path(n, s)


def restore(n, s):
    if n in prior:
        return prev.restore(n, s)
    ck = checkpoint(path(n, s))
    assert (ck["arm"], ck["seed"], ck["step"], ck["fold"]) == (n, s, 8000, None)
    model = candidate(n, s, ck["f0"])
    model.load_state_dict(ck["network"])
    return wrapper(model, ck["stats"], ck["clock"]).eval()
