"""Rebuild matched starts and freeze training-only calibration and weights."""
from itertools import combinations
import numpy as np
import pandas as pd
import torch
from e25_design import (
    frozen,
    LOCAL as OLD,
    OUT as PREVIOUS,
    close,
    LIMIT,
    point,
    DAYS,
    SEEDS,
    load,
)
from e25_trial import assign, score as old_score
from e21_models import Model, valid
from e24_replay import simulator, history, command

LOCAL = OLD.with_name("fwav00-e26")
OUT = PREVIOUS.with_name("diagnostics_e26")
MODELS = [0, *SEEDS]
READINGS = ["H0", "H", "J", "Q"]
SCALES = [1.0, 1.5]


def select(x, t, paths):
    sub = x[x.S & (x["mode"] == 3)]
    assert len(sub) == 147
    for i in sub.index:
        for k in "AB":
            for s in MODELS:
                r = paths[i, ("P" if s else "N") + k, s]
                assert r.hits.all() and not r.fail and not r.outside
    z = {}
    for i, r in sub.iterrows():
        a = t[r.idx, :6]
        z[i] = point(a[5, :5], a[3, :5], a[5, 5:], a[4, 5:])
    rows = []
    for fid, f in sub.groupby("fid"):
        choices = []
        for i, k in combinations(sorted(f.index), 2):
            if (
                f.at[i, "sign"] != f.at[k, "sign"]
                or abs(int(f.at[i, "us"]) - int(f.at[k, "us"])) < 3200000
            ):
                continue
            diff = (z[i] - z[k]) / LIMIT
            if abs(diff[6]) <= 1:
                choices.append((np.linalg.norm(diff), i, k))
        if choices:
            distance, i, k = min(choices)
            rows.append(
                dict(
                    fid=fid,
                    day=f.at[i, "day"],
                    i=i,
                    k=k,
                    sign=f.at[i, "sign"],
                    distance=distance,
                )
            )
    pool = pd.DataFrame(rows).sort_values(["day", "distance", "fid", "i", "k"])

    def take(p):
        return (
            p.assign(turn=p.groupby("day").cumcount())
            .sort_values(["turn", "day"])
            .head(12)
            .reset_index(drop=True)
        )

    old = take(pool)
    saved = pd.read_pickle(OLD / "blocks.pkl")
    for col in ["fid", "day", "i", "k", "sign"]:
        np.testing.assert_array_equal(old[col], saved[col])
    close(old.distance, saved.distance)
    left = pool[~pool.fid.isin(old.fid)]
    main = take(left)
    assert set(old.fid).isdisjoint(main.fid) and main.fid.nunique() == 12
    counts = lambda frame: frame.groupby("day").size().reindex(DAYS, fill_value=0)
    assert counts(left).tolist() == [2, 0, 6, 3, 3, 3, 0] and counts(main).tolist() == [
        2,
        0,
        3,
        3,
        2,
        2,
        0,
    ]
    pd.DataFrame(
        dict(
            supported=counts(sub),
            eligible=counts(pool),
            old=counts(old),
            remaining=counts(left),
            selected=counts(main),
            positive=counts(main[main.sign > 0]),
            negative=counts(main[main.sign < 0]),
        )
    ).to_csv(OUT / "coverage.csv")
    return old, main


def transform(p, rows, t):
    # Both channels use the same initial state and the same turn direction.
    start = t[rows.idx, 5, 0]
    assert (t[rows.idx, 5, 4] == 0).all()
    y = np.asarray(p, dtype=float)[:, :, [4, 0]].copy()
    y[:, :, 1] -= start[:, None]
    delta = np.diff(y, axis=1, prepend=0.0)
    return (
        np.degrees(delta.transpose(0, 2, 1).reshape(len(rows), 20))
        * rows.sign.values[:, None]
    )


def cached(rows, t, paths, k):
    return np.stack(
        [
            transform(
                np.stack(
                    [paths[i, ("P" if s else "N") + k, s].path for i in rows.index]
                ),
                rows,
                t,
            )
            for s in MODELS
        ]
    )


def avg(z, s):
    return np.mean([z[j] for j, k in enumerate(MODELS) if k and k != s], axis=0)


def templates(a, b, s):
    na, nb = a[0], b[0]
    pa, pb = avg(a, s), avg(b, s)
    return (na + nb + pa + pb) / 4, nb - na, pb - pa


def residual(f, rows, t, s):
    return transform(t[rows.idx, 6:, :5], rows, t) - (f[0] + avg(f, s)) / 2


def old_rates(rows, t, paths):
    a, b, f = [cached(rows, t, paths, k) for k in "ABF"]
    arms = assign(12)
    rates = []
    for scale in SCALES:
        values = []
        for s in SEEDS:
            c, n, p = templates(a, b, s)
            e = residual(f, rows, t, s)
            yaw = lambda v: v[..., :10].cumsum(-1)
            for truth, d in [("N", n), ("P", (b - a)[MODELS.index(s)])]:
                obs = c + scale * e + arms[..., None] * d / 2
                scores = old_score(arms, yaw(obs), yaw(c), yaw(n), yaw(p))["time"]
                with np.load(OLD / f"main_BA_{s}_{scale}_{truth}.npz") as ref:
                    np.testing.assert_array_equal(arms, ref["a"])
                    close(yaw(obs), ref["visible"])
                    close(scores, ref["time"])
                signed = scores if truth == "N" else -scores
                values.append(((signed > 1e-9) + 0.5 * (abs(signed) <= 1e-9)).mean())
        rates.append(min(values))
    close(rates, [0.658203125, 0.60888671875])
    return rates


@torch.inference_mode()
def replay(d, rows, t, fit):
    dest = LOCAL / f"calibration{d}.npz"
    if not dest.exists():
        n = Model(fit, "N")
        nets = [simulator(d, s, fit) for s in SEEDS]
        for net in nets:
            del net.heads["D"]
        trajectories = []
        for idx in rows.idx:
            prefix = t[idx, :6]
            u = t[idx, 5:15, 5:]
            path, ok = n.rollout((prefix[:, :5], prefix[:5, 5:]), 3, u)
            assert ok
            ps = [
                net.rollout(*history(prefix, 3), command(u))["P"][0].numpy()
                for net in nets
            ]
            trajectories.append(np.stack([path, *ps]))
        np.savez(dest, ids=rows.index, idx=rows.idx, paths=np.stack(trajectories, 1))
    with np.load(dest) as data:
        np.testing.assert_array_equal(rows.index, data["ids"])
        np.testing.assert_array_equal(rows.idx, data["idx"])
        p = data["paths"]
    assert p.shape == (4, len(rows), 10, 5) and all(map(valid, p.reshape(-1, 5)))
    return np.stack([transform(v, rows, t) for v in p])


def shrink(x):
    n, p = x.shape
    assert n and p == 20
    S = x.T @ x / n
    mu = np.trace(S) / p
    alpha = (S * S).sum() / p**2
    den = (n + 1) * (alpha - mu**2 / p)
    rho = 1 if den <= 0 else min(1, (alpha + mu**2) / den)
    C = (1 - rho) * S + rho * mu * np.eye(p)
    np.linalg.cholesky(C)
    return C, rho


def weights(C, g):
    v = g.copy()
    v[10:] = 0
    b = g - v
    h = np.r_[np.linalg.solve(C[:10, :10], g[:10]), np.zeros(10)]
    mv, mb = np.linalg.solve(C, np.column_stack([v, b])).T
    q = mv if not b.any() else mv - mb * ((b @ mv) / (b @ mb))
    return np.stack([v, h, mv + mb, q])


def ids(blocks):
    return blocks[["i", "k"]].to_numpy().ravel()


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    LOCAL.mkdir(exist_ok=True, mode=0o700)
    OUT.mkdir(exist_ok=True)
    _, t, x, paths = frozen()
    old, blocks = select(x, t, paths)
    print("E25", old_rates(x.loc[ids(old)], t, paths), flush=True)
    blocks.to_pickle(LOCAL / "blocks.pkl")
    main = x.loc[ids(blocks)]
    assert main.index.is_unique and main.day.nunique() == 5
    a, b = [cached(main, t, paths, k) for k in "AB"]
    stats = []
    cov = {}
    for d in sorted(main.day.unique()):
        rows = x[(x["mode"] == 3) & (x.day != d) & ~x.fid.isin(blocks.fid)]
        fit = load(f"fit{d}")
        assert len(rows) > 0 and rows.idx.isin(fit["train"]).all()
        f = replay(d, rows, t, fit)
        for s in SEEDS:
            C, rho = shrink(residual(f, rows, t, s))
            cov[d, s] = C
            stats.append(
                dict(
                    day=d,
                    held=s,
                    rows=len(rows),
                    flights=rows.fid.nunique(),
                    rho=rho,
                    condition=np.linalg.cond(C),
                )
            )
        print(d, len(rows), rows.fid.nunique(), flush=True)
    pd.DataFrame(stats).to_csv(OUT / "calibration.csv", index=False)
    for s in SEEDS:
        c, n, p = templates(a, b, s)
        matrices = np.stack([cov[d, s] for d in main.day])
        w = np.stack([weights(C, g) for C, g in zip(matrices, n - p)], 1)
        np.savez(
            LOCAL / f"fixed{s}.npz",
            ids=main.index,
            c=c,
            n=n,
            p=p,
            C=matrices,
            w=w,
            ps=(b - a)[MODELS.index(s)],
        )


if __name__ == "__main__":
    main()
