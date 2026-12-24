"""Mission train only. Run from repository root. All indices are zero-based."""
from pathlib import Path
from hashlib import sha256
import io
import json
import subprocess

import numpy as np
import pandas as pd

cfg = json.loads(Path(__file__).with_name("config.json").read_text())
axes = "vx vy vD p q r".split()
local = {a: Path(f"outputs/mission-p1-horizon-1{a}/local") for a in "abc"}


def table(folder, name):
    ref = f"{cfg['reference']}:experiments/mission_{folder}/{name}"
    raw = subprocess.check_output(["git", "show", ref])
    return pd.read_csv(io.BytesIO(raw), compression="gzip" if name.endswith(".gz") else None)


def digest(d):
    return sha256(d["key idx t_us date flight".split()].to_csv(index=False).encode()).hexdigest()


def harmonics(t):
    return np.stack([np.cos(t), np.sin(t), np.cos(2*t), np.sin(2*t)], -1)


def history(y, phase):
    p = phase[:, :25, 0]
    one = np.ones_like(p)
    x = np.concatenate([one[..., None], (one*np.linspace(-.5, .5, 25))[..., None],
                        harmonics(p)], -1)
    u, s, v = np.linalg.svd(x, full_matrices=False)
    if not np.all(s[:, -1] > 1e-10*s[:, 0]):
        raise ValueError("rank deficient history")
    coef = (v.transpose(0, 2, 1)/s[:, None]) @ (u.transpose(0, 2, 1) @ y[:, :25])
    return coef, s[:, 0]/s[:, -1], np.ptp(np.unwrap(p), axis=1)/(2*np.pi)


def step(y, u, phase, clock, k, held=False, coef=None):
    """One direct horizon or one transition. No array view into future samples."""
    if not 0 <= k < 50:
        raise ValueError(k)
    y, phase = y[:, :26].astype(float), phase[:, :26].astype(float)
    ref = u[:, :27 if held else 27+k].astype(float)
    if held:
        ref = np.concatenate([ref, ref[:, -1:].repeat(k, axis=1)], 1)
    if ref.shape[1] != 27+k or y.shape[1:] != (26, 8) or phase.shape[1:] != (26, 2):
        raise ValueError("incomplete prefix")
    if coef is None:
        coef = history(y, phase)[0]
    t, h = phase[:, 25].T
    for j in range(k+1):
        a = ref[:, 26+j-int(clock["delay"]), 2]
        hz = h*clock["p"] + (1-clock["p"])*(clock["bias"]+clock["gain"]*a)
        t = t + .02*np.pi*(h+hz)
        h = hz
    cs = harmonics(t)
    c, s = cs[:, ::2, None], cs[:, 1::2, None]
    x, z = coef[:, 2::2], coef[:, 3::2]
    rotated = np.stack([x*c+z*s, z*c-x*s], 2).reshape(-1, 4, 8)
    return dict(R=y[:, :25], origin=y[:, 25], ref=ref, past=phase[:, :25],
                start=phase[:, 25], theta=t, delta=t-phase[:, 25, 0], cs=cs,
                hz=h, lead=np.full(len(y), .02*(k+1)), L=coef[:, :2],
                raw=coef[:, 2:], H=rotated)


class Mission:
    def __init__(self):
        sources = table("propagation_cross_date_v25", "sources.csv")
        self.src = {Path(k).name: (Path(k), v) for k, v in sources.values}
        path, expected = self.src["train.csv.gz"]
        assert sha256(path.read_bytes()).hexdigest() == expected
        d = self.rows = pd.read_csv(path)
        assert len(d) == 32086 and d.split.eq("train").all()
        assert digest(d) == self.src["train_ordered_keys"][1]
        assert d.flight.nunique() == 73 and d.groupby("flight").date.nunique().max() == 1
        self.index = pd.MultiIndex.from_frame(d[["key", "idx"]])
        assert self.index.is_unique
        self.clocks = json.loads((local["a"]/"clock.json").read_text())
        with np.load(local["a"]/"verified.npz") as z:
            self.y, self.u, self.phase = [z[n][:, :m].astype(float)
                                          for n, m in zip(("y","u","ph"), (26,76,26))]
        with np.load(local["a"]/"inputs.npz") as z:
            self.ts = z["sel"]
        assert self.ts.dtype == bool and len(self.ts) == len(d)
        check = d.assign(flight=pd.factorize(d.flight)[0])[self.ts].reset_index(drop=True)
        for stage in "bc":
            m = pd.read_csv(local[stage]/"selected.csv")
            pd.testing.assert_frame_equal(m, check[m.columns])
        for r in table("harmonic_readout_2b", "support.csv").itertuples():
            f = r.fold
            test = d.fold == f
            assert sorted(d.date[test].unique()) == [f"2026-09-{i:02}" for i in cfg["days"][f]]
            assert not set(d.date[test]) & set(d.date[~test])
            assert digest(d[test & self.ts]) == r.selected_keys
            assert self.clocks[f]["delay"] == cfg["delay"][f]
        assert check.groupby("fold").size().tolist() == [848,984,2250]
        assert all(np.isfinite(x).all() for x in (self.y,self.u,self.phase))
        self.coef, self.cond, self.cycles = history(self.y,self.phase)

    def keys(self, fold, side="eval", support=None):
        if fold not in range(3) or side not in ("train","eval"):
            raise ValueError((fold,side))
        if support is None:
            support = "dense" if side == "train" else "TS"
        if support not in cfg["support"]:
            raise ValueError(support)
        mask = (self.rows.fold.to_numpy() == fold) == (side == "eval")
        return self.index[mask & (self.ts if support == "TS" else True)]

    def positions(self, fold, side, keys):
        if np.any(self.keys(fold,side,"dense").get_indexer(keys) < 0):
            raise ValueError("outside split")
        i = self.index.get_indexer(keys)
        if not len(i) or len(set(i)) != len(i):
            raise ValueError("empty or duplicate keys")
        return i

    def inputs(self, fold, side, keys, held=False):
        i = self.positions(fold, side, keys)
        for k in range(50):
            yield step(self.y[i], self.u[i, :27 if held else 27+k], self.phase[i],
                       self.clocks[fold], k, held, self.coef[i])

    def labels(self, keys):
        i = self.index.get_indexer(keys)
        if np.any(i < 0):
            raise KeyError("unknown origin")
        return np.load(self.src["train_y.npy"][0], mmap_mode="r")[i,26:,2:].astype(float)


def direct_tokens(steps):
    """Pack per-lead records; downstream time mixing MUST be causal."""
    packed = {}
    for k,x in enumerate(steps):
        if not k:
            packed.update({n:x[n] for n in ("R","origin","past","start","L","raw")})
            packed["past_ref"] = x["ref"][:,:26].copy()
            tokens = {n:[] for n in ("command","theta","delta","cs","hz","lead","H")}
        for n in tokens:
            tokens[n].append(x["ref"][:,-1].copy() if n=="command" else x[n])
    if not packed or k != 49:
        raise ValueError("expected 50 leads")
    packed.update({n:np.stack(v,axis=1) for n,v in tokens.items()})
    return packed
