import sys, hashlib, itertools
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V24 = ROOT.parent / "mission_boundary_propagation_v24"
sys.path.insert(0, str(V24))
import core24 as v24
from core24 import (
    net,
    m,
    torch,
    nn,
    np,
    pd,
    Data,
    SEEDS,
    checkpoint,
    wrapper,
    encode,
    raw,
    physical,
    prefix,
    digest,
    boot,
    v16,
    old,
    prev,
)

V21 = m.ROOT
L = ROOT / "local"
L.mkdir(exist_ok=True)
prior = dict(WD="M14M2_T3", S24="M14M4_T3", F="M14M10_T3")
new = ["WD4", "S4", "F4"]
models = list(prior) + new
folds = pd.read_csv(V21 / "folds.csv").set_index("fold")
jobs = list(itertools.product(range(3), SEEDS, new))


def path(n, s, f):
    assert f in range(3)
    if n in new:
        return L / f"{n}_{s}_fold{f}.pt"
    return net.weight("B1" if n == "B1" else prior[n], s, f)


def pred(n, s, f):
    return path(n, s, f).with_suffix(".npy")


def build(n, s, f0):
    return (v24.Shared if n == "S4" else prev.Shared)(n, s, f0)


def restore(n, s, f):
    if n in prior:
        return net.restore(prior[n], s, f)
    c = checkpoint(path(n, s, f))
    model = build(n, s, c["f0"])
    model.load_state_dict(c["network"])
    return wrapper(model, c["stats"], c["clock"]).eval()


def indices(d, f):
    return np.flatnonzero(d.r.fold == f)


def scatter(d, n, s):
    y = np.empty_like(d.y[:, 26:])
    count = np.zeros(len(y), int)
    for f in range(3):
        ix = indices(d, f)
        a = np.load(pred(n, s, f))
        assert a.shape == y[ix].shape and a.dtype == y.dtype and np.isfinite(a).all()
        y[ix] = a
        count[ix] += 1
    assert (count == 1).all()
    return y


def score(d, n, s):
    y = scatter(d, n, s)
    tab = d.score(y, n, s)
    e = (y[:, :, 5:7].astype(float) - d.y[:, 26:, 5:7]) ** 2
    rows = []
    for (day, flight), ix in d.groups.items():
        z = e[ix].mean(0)
        for k, (i, j) in {**m.bands, **m.leads}.items():
            rows.append([day, flight, k, len(ix), *z[i:j].mean(0)])
    return tab.merge(pd.DataFrame(rows, columns="date flight band n p2 q2".split()), validate="1:1")
