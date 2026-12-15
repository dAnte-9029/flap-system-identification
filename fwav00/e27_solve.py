"""N-only policy design. Tree code = 16 * prefix + binary h0 h1 h2 h3."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import torch
from e21_models import Model, valid
from e21_run import load
from e25_design import DAYS, ROOT, LOCAL as E25, L

LOCAL = ROOT.with_name("fwav00-e27")
OUT = Path(__file__).with_name("diagnostics_e27")
LEAVES = "ALBH"
NAMES = ["E0", "E1", "R0", "R1", "N"]
T = np.arange(121) * 0.25
EPS = 1e-9
BITS = np.array(list(product(range(2), repeat=4)) * 2)
PREFIX = np.arange(32) // 16
CONSTANT = np.array([0, 15, 16, 31])
TABLE = 2 * PREFIX[:, None] + BITS


def metadata():
    df, t, ev = load("data")
    x = pd.read_pickle(ROOT / "events.pkl")[["idx", "fid", "day", "mode", "sign", "S"]]
    assert (
        len(x) == 414
        and x.index.is_unique
        and x.idx.is_unique
        and 26 not in set(df.fid)
    )
    mid = ev[ev.mid]
    np.testing.assert_array_equal(x.index, mid.index)
    for col in ["idx", "fid", "day", "mode", "sign"]:
        np.testing.assert_array_equal(x[col], mid[col])
    for col in ["fid", "block", "k", "mode", "day"]:
        np.testing.assert_array_equal(df.loc[x.idx, col], mid[col])
    np.testing.assert_array_equal(x.S, load("support").loc[x.index, "S"])
    np.testing.assert_array_equal(x.sign, np.sign(t[x.idx, 5, 5]))
    x = x[x["mode"] == 3]
    sub = x[x.S]
    assert len(x) == 247 and sub.fid.nunique() == 30
    assert sub.groupby("day").size().tolist() == [11, 1, 44, 24, 34, 25, 8]
    return df, t, x, sub


def directed(p, sign):
    return np.rad2deg(np.asarray(p, float)[..., [4, 0]]) * sign


def n_candidates(sub):
    extra = pd.read_pickle(E25 / "L.pkl")
    inputs = {}
    for d in DAYS:
        f = pd.read_pickle(ROOT / f"paths{d}.pkl")
        rows = f[(f.seed == 0) & f.kind.isin(["NA", "NB", "NH"])]
        assert (rows.day == d).all()
        for r in rows.itertuples():
            if r.origin in sub.index:
                assert sub.at[r.origin, "day"] == d
                inputs[r.origin, r.kind[1]] = r.path
    for r in extra[(extra.seed == 0) & (extra.kind == "NL")].itertuples():
        inputs[r.origin, "L"] = r.path
    return {
        i: directed([inputs[i, k] for k in LEAVES], row.sign)
        for i, row in sub.iterrows()
    }


def calibration(d, df, t, x):
    fit = load(f"fit{d}")
    np.testing.assert_array_equal(fit["train"], df.index[df.day != d])
    assert set(df.loc[fit["train"], "day"]) == set(DAYS + [14]) - {d}
    rows = x[x.day != d]
    assert rows.idx.isin(fit["train"]).all() and rows.day.nunique() == 6
    assert len(rows) == [221, 242, 177, 217, 194, 209, 222][DAYS.index(d)]
    dest = LOCAL / f"cal{d}.npz"
    if not dest.exists():
        cache = {}
        old = LOCAL.with_name("fwav00-e26") / f"calibration{d}.npz"
        if old.exists():
            with np.load(old) as z:
                np.testing.assert_array_equal(rows.loc[z["ids"], "idx"], z["idx"])
                cache = dict(zip(z["ids"], z["paths"][0]))
        reused = len(cache)
        net = Model(fit, "N")
        for i, k in rows.idx.items():
            if i not in cache:
                a = t[k]
                p, ok = net.rollout((a[:6, :5], a[:5, 5:]), 3, a[5:15, 5:])
                if not ok:
                    raise FloatingPointError((d, i))
                cache[i] = p
        np.savez(
            dest,
            origin=rows.index,
            idx=rows.idx,
            paths=np.stack([cache[i] for i in rows.index]),
            reused=reused,
        )
    with np.load(dest) as z:
        np.testing.assert_array_equal(rows.index, z["origin"])
        np.testing.assert_array_equal(rows.idx, z["idx"])
        p = z["paths"]
        reused = int(z["reused"])
    assert p.shape == (len(rows), 10, 5) and all(map(valid, p.reshape(-1, 5)))
    sign = rows.sign.to_numpy()[:, None, None]
    e = directed(t[rows.idx, 6:, :5], sign) - directed(p, sign)
    return rows.day.to_numpy(), e, reused


def observe(visible, reference):
    delta = visible - reference
    return (delta[..., 0] >= -EPS).astype(int) * 2 + (delta[..., 1] >= -EPS).astype(int)


def cost(end):
    return abs(end[..., 0, None] - T) + 0.25 * abs(end[..., 1, None])


def choose(primary, secondary, allowed):
    # Columns are targets. Ranking after both tolerance comparisons is fixed.
    def narrow(mask, v):
        return mask & (v <= np.where(mask, v, np.inf).min(0) + EPS)

    mask = narrow(narrow(allowed, primary), secondary)
    order = np.r_[CONSTANT, np.setdiff1d(np.arange(32), CONSTANT)]
    assert mask.any(0).all()
    return order[mask[order].argmax(0)]


def solve(n, e, days):
    assert np.isfinite(n).all() and np.isfinite(e).all()
    # Scenarios x leaves x targets, subtract the four-leaf oracle first.
    loss = cost(n[None, :, 9] + e[:, None, 9])
    regret = loss - loss.min(1, keepdims=True)
    visible = n[None, ::2, 1] + e[:, None, 1]
    h = observe(visible, n[None, ::2, 1])
    seen = np.stack([np.bincount(v, minlength=4) > 0 for v in h.T])
    daily = []
    for d in np.unique(days):
        group = days == d
        by_h = np.zeros((2, 4, 2, len(T)))
        for p in range(2):
            np.add.at(by_h[p], h[group, p], regret[group, 2 * p : 2 * p + 2])
        daily.append(by_h[PREFIX[:, None], np.arange(4), BITS].sum(1) / group.sum())
    daily = np.stack(daily)
    mean, worst = daily.mean(0), daily.max(0)
    const = np.isin(np.arange(32), CONSTANT)[:, None]
    result = []
    for primary, secondary in [(mean, worst), (worst, mean)]:
        fixed = choose(primary, secondary, const)
        allowed = np.broadcast_to(const, primary.shape).copy()
        for p in (0, 1):
            same = const & (PREFIX[:, None] == p)
            default = choose(primary, secondary, same) % 16
            # Actual unique bit strings after filling unseen bits; preserve constants.
            filled = np.where(
                seen[p][None, :, None], BITS[1:15, :, None], BITS[default].T[None]
            )
            codes = (filled * np.array([8, 4, 2, 1])[None, :, None]).sum(1) + 16 * p
            allowed[codes, np.arange(len(T))] = True
        adaptive = choose(primary, secondary, allowed)
        assert (
            primary[adaptive, np.arange(len(T))]
            <= primary[fixed, np.arange(len(T))] + EPS
        ).all()
        result.extend([fixed, adaptive])
    direct = cost(n[:, 9])
    result.append(CONSTANT[(direct <= direct.min(0) + EPS).argmax(0)])
    return np.stack(result), seen


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    df, t, x, sub = metadata()
    candidates = n_candidates(sub)
    rows = []
    locked = {}
    for d, g in sub.groupby("day"):
        days, e, reused = calibration(d, df, t, x)
        for i in g.index:
            locked[i] = solve(candidates[i], e, days)
        rows.append(
            dict(
                day=d,
                starts=len(g),
                flights=g.fid.nunique(),
                calibration=len(days),
                reused=reused,
                new=len(days) - reused,
                **{f"h{k}": sum(observe(e[:, 1], 0) == k) for k in range(4)},
            )
        )
    policies, seen = map(np.stack, zip(*(locked[i] for i in sub.index)))
    dest = LOCAL / "locked.npz"
    arrays = dict(
        origin=sub.index.to_numpy(), idx=sub.idx.to_numpy(), trees=policies, seen=seen
    )
    if dest.exists():
        with np.load(dest) as old:
            for k, v in arrays.items():
                np.testing.assert_array_equal(old[k], v)
    else:
        np.savez(dest, **arrays)
    pd.DataFrame(rows).to_csv(OUT / "coverage.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), policies.shape)


if __name__ == "__main__":
    main()
