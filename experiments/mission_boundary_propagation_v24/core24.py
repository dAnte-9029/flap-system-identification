from pathlib import Path
import sys

ROOT24 = Path(__file__).resolve().parent
V23 = ROOT24.parent / "mission_time_sharing_v23"
sys.path.insert(0, str(V23))
import model23 as prev
from model23 import *

L = ROOT24 / "local"
L.mkdir(exist_ok=True)
prev.L = old.trees / "mission-time-sharing-v23/experiments" / V23.name / "local"
models = ["WD", "S24", "F", "WD4", "S4", "F4"]
prior = ["W"] + [n for n in models if n != "S4"]
templates = {"S4": "S"}
old.names["S24"] = old.names["S"]


def path(n, s):
    return L / f"S4_{s}.pt" if n == "S4" else prev.path(n, s)


def pred(n, s):
    return path(n, s).with_suffix(".npy") if n == "S4" else prev.pred(n, s)


class Shared(prev.Shared):
    def __init__(self, name, seed, f0):
        assert name == "S4"
        super().__init__("F4", seed, f0)
        self.mode = "M4"


def restore(n, s):
    if n == "S24":
        return old.restore("S", s)
    if n != "S4":
        return prev.restore(n, s)
    ck = checkpoint(path(n, s))
    model = Shared(n, s, ck["f0"])
    model.load_state_dict(ck["network"])
    return wrapper(model, ck["stats"], ck["clock"]).eval()


def score(d, n, s):
    return prev.score(d, n, s) if n != "S4" else score4(d, n, s)


def score4(d, n, s):
    y = np.load(pred(n, s))
    assert y.shape == d.y[:, 26:].shape and np.isfinite(y).all()
    tab = d.score(y, n, s)
    e = (y[:, :, 5:7].astype(float) - d.y[:, 26:, 5:7]) ** 2
    rows = []
    for (day, f), ix in d.groups.items():
        z = e[ix].mean(0)
        for k, (a, b) in {**m.bands, **m.leads}.items():
            rows.append([day, f, k, len(ix), *z[a:b].mean(0)])
    return tab.merge(
        pd.DataFrame(rows, columns="date flight band n p2 q2".split()), how="left", validate="1:1"
    )
