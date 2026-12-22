"""Train-only roster and deterministic, label-free feature construction."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

A = Path("../mission_response_persistence_2a")
H = Path("../mission_harmonic_history_v21")
V = Path("../mission_propagation_cross_date_v25")
CACHE = Path.cwd().parents[2] / "mission-response-persistence-2a/experiments" / A.name / "local"
ARCH = Path("../mission_output/archive")
SEEDS = (17, 23, 42)
ARMS = {"WD": "M14M2_T3", "F": "M14M10_T3"}
CH = [0, 1, 4, 5, 6, 7]
sources = {Path(p).name: (Path(p), h) for p, h in pd.read_csv(V / "sources.csv").values}
contract = pd.read_csv(V / "contract.csv").set_index(["fold", "seed"])
clocks = json.loads((CACHE / "clocks.json").read_text())


def checked(path):
    assert sha256(path.read_bytes()).hexdigest() == sources[path.name][1], path
    return path


def keys(r):
    return sha256(r["key idx t_us date flight".split()].to_csv(index=False).encode()).hexdigest()


def roster():
    raw = pd.read_csv(checked(ARCH / "train.csv.gz"))
    assert keys(raw) == sources["train_ordered_keys"][1] and raw.split.eq("train").all()
    assert len(raw) == 32086 and not raw.duplicated(["key", "idx"]).any()
    identity = raw["flight log sha256 key date fold".split()].drop_duplicates()
    assert len(identity) == 73 and (identity.nunique().values == [73, 73, 73, 73, 12, 3]).all()
    cols = ["fold", "date", "flight"]
    pd.testing.assert_frame_equal(
        raw.groupby(cols).size().reset_index(name="windows"), pd.read_csv(V / "support.csv")
    )
    with np.load(CACHE / "locked.npz") as z:
        sel, nn, x, a = [z[k] for k in ["sel", "nn", "x", "a"]]
    assert sel.dtype == bool and sel.shape == (32086,) and sel.sum() == 4082
    d = raw.iloc[np.flatnonzero(sel)].reset_index(drop=True)
    assert d.sort_values("t_us").groupby("flight").t_us.diff().min() > 1500000
    assert np.array_equal(sel, pd.read_csv(CACHE / "history.csv").selected)
    pd.testing.assert_frame_equal(
        d.groupby(cols).size().reset_index(name="TS"),
        pd.read_csv(A / "coverage.csv")[cols + ["TS"]],
    )
    assert nn.shape == (4082, 12) and nn.min() >= 0 and nn.max() < 4082
    assert (d.fold.values[nn] != d.fold.values[:, None]).all() and (
        d.date.values[nn] != d.date.values[:, None]
    ).all()
    assert all(len(set(row)) == 12 for row in d.sha256.values[nn])
    for f in range(3):
        ev = raw.fold == f
        assert raw[ev].date.nunique() == 4 and not set(raw[ev].date) & set(raw[~ev].date)
        for s in SEEDS:
            c = contract.loc[f, s]
            assert (keys(raw[ev]), keys(raw[~ev]), ev.sum(), (~ev).sum()) == (
                c.eval_keys,
                c.fit_keys,
                c["eval"],
                c.fit,
            )
        assert keys(raw[ev].iloc[np.flatnonzero(sel[ev])]) == keys(d[d.fold == f])
    return raw, sel, d, x, a, nn


def phase(o, u, c):
    angle, h = o.astype(float).T
    result = []
    for k in range(1, 11):
        j = 25 + k - int(c["delay"])
        assert 0 <= j <= 25 + k
        new = c["p"] * h + (1 - c["p"]) * (c["bias"] + c["gain"] * u[:, j, 2].astype(float))
        angle = angle + 0.02 * np.pi * (h + new)
        h = new
        result.append(angle)
    return np.stack(result[5:], 1)


def harmonic(t):
    return np.exp(1j * t[..., None] * np.arange(1, 5))


def split(z):
    return np.concatenate([z.real, z.imag], axis=-1)


def waves(hist, o, u, x, a, template, c):
    assert hist.shape[1:] == (26, 8) and o.shape[1:] == (2,)
    p = phase(o, u, c)
    B = np.stack([np.cos(p), np.sin(p), np.cos(2 * p), np.sin(2 * p)], -1)
    T, S = [x[:, None, 7:9] + B @ coef for coef in [template, a]]
    mu = hist[:, -16:, CH].astype(float).mean(1)
    centered = hist[:, -1:-17:-1, CH] - mu[:, None]
    theta = -0.04 * np.pi * o[:, 1, None].astype(float) * np.arange(16)
    D = harmonic(p - o[:, :1])
    Ht = harmonic(theta)
    C = Ht.conj().transpose(0, 2, 1) @ centered / 16
    plus = C[:, None] * D[..., None]
    minus = C[:, None] * D.conj()[..., None]

    # Direct cosine kernel; independently check its feature-space equivalent.
    def kernel(left):
        diff = left[:, :, None] - theta[:, None, :]
        return 2 * sum(np.cos(h * diff) for h in range(1, 5))

    cross = kernel(p - o[:, :1])
    K = mu[:, None] + cross @ np.linalg.solve(kernel(theta) + 0.16 * np.eye(16), centered)
    features = np.sqrt(2) * split(Ht)
    ft = features.transpose(0, 2, 1)
    primal = (
        np.sqrt(2) * split(D) @ np.linalg.solve(ft @ features + 0.16 * np.eye(8), ft @ centered)
    )
    checks = dict(
        primal=abs(K - mu[:, None] - primal).max(),
        kernel=abs(cross @ centered - 32 * plus.real.sum(2)).max(),
    )
    assert max(checks.values()) < 1e-10
    tile = lambda z: np.broadcast_to(z[:, None], (len(z), 5, z.shape[-1]))
    pair = lambda z: split(z.reshape(len(z), 5, 24))
    return (
        dict(
            T=T,
            S=S,
            M=(T + S) / 2,
            K=K,
            mu=tile(mu),
            psi=split(D),
            C=tile(split(C.reshape(len(C), 24))),
            Z=pair(plus),
            minus=pair(minus),
            phase=p,
        ),
        checks,
    )
