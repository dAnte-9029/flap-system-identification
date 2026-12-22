import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from concurrent.futures import ThreadPoolExecutor
from audit import archive, Path

tau = 2 * np.pi


def data():
    z = np.load("local/grid.npz")
    return (
        pd.read_csv(archive / "train.csv.gz"),
        np.load(archive / "train_y.npy").astype(float),
        np.load(archive / "train_u.npy").astype(float),
        z["ph"],
        z["age"],
    )


def B(p):
    return np.stack([np.cos(p), np.sin(p), np.cos(2 * p), np.sin(2 * p)], -1)


def design(t, p):
    return np.concatenate([np.stack([np.ones_like(p), t + np.zeros_like(p)], -1), B(p)], -1)


def fit(y, p, end):
    s = slice(end - 16, end)
    A = design(np.linspace(-0.5, 0.5, 16), p[:, s])
    c = np.linalg.pinv(A) @ y[:, s]
    cond = np.linalg.cond(A)
    rms = np.sqrt(np.mean((A @ c - y[:, s]) ** 2, 1))
    ok = (np.linalg.matrix_rank(A) == 6) & (cond < 100)
    return c[:, 0], c[:, 2:, 5:7], ok, cond, rms


def predict(o, u, fold):
    th = np.empty((len(o), 50))
    for f, c in enumerate(json.loads(Path("local/clocks.json").read_text())):
        i = fold == f
        h = o[i, 1]
        t = o[i, 0]
        for k in range(50):
            j = 26 + k - int(c["delay"])
            assert 0 <= j <= 26 + k
            hz = h * c["p"] + (1 - c["p"]) * (c["bias"] + c["gain"] * u[i, j, 2])
            t = t + 0.02 * np.pi * (h + hz)
            th[i, k] = t
            h = hz
    return th


def history(d, y, u, ph, age):
    p = ph[:, :26, 0]
    inc = np.diff(np.unwrap(p))
    valid = (
        ((inc > 0) & (inc < np.pi)).all(1)
        & (ph[:, :26, 1] > 0).all(1)
        & ((age[:, :26] >= 0) & (age[:, :26] <= 0.06)).all(1)
    )
    assert np.isfinite(y[:, :26]).all() and np.isfinite(u[:, :26]).all() and np.isfinite(p).all()
    b, a, ok, cond, rms = fit(y, p, 24)
    _, old, ok2, c2, _ = fit(y, p, 21)
    chosen = np.zeros(len(d), bool)
    for _, g in d[ok & valid].sort_values("t_us").groupby("flight"):
        last = -np.inf
        for j, t in g.t_us.items():
            if t - last > 1500000:
                chosen[j] = True
                last = t
    x = np.c_[ph[:, 25], b, u[:, 10:26].mean(1)]
    return (
        chosen,
        x,
        a,
        old,
        ok2,
        dict(
            grid_history=valid,
            fit_history=valid & ok,
            selected=chosen,
            cond=cond,
            old_cond=c2,
            rms_p=rms[:, 5],
            rms_q=rms[:, 6],
        ),
    )


groups = np.array([1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3])
names = "radian Hz roll pitch vx vy vd p q r roll_ref pitch_ref thrust".split()


def match(d, x, f, record=True):
    ref = np.flatnonzero(d.fold != f)
    ev = np.flatnonzero(d.fold == f)
    flight = d.flight.to_numpy()
    day = d.date.to_numpy()
    t = d.t_us.to_numpy()
    scale = np.maximum(x[ref].std(0), 1e-6)
    scale[0] = np.pi

    def dist(i, j):
        z = x / (scale * np.sqrt(groups))
        a = cdist(z[i, 1:], z[j, 1:], "sqeuclidean")
        dp = np.abs(x[i, 0, None] - x[j, 0])
        return np.sqrt(a + (np.minimum(dp, tau - dp) / np.pi) ** 2)

    def candidates(i):
        return (day[i, None] == day[i]) & (flight[i, None] != flight[i])

    rr = dist(ref, ref)
    rr[~candidates(ref)] = np.inf
    cap = np.quantile(rr.min(1), 0.95)
    del rr
    assert np.isfinite(cap)
    er = dist(ev, ref)
    near = []
    for h in np.unique(flight[ref]):
        j = np.flatnonzero(flight[ref] == h)
        near.append(j[er[:, j].argmin(1)])
    near = np.array(near).T
    i = np.arange(len(ev))[:, None]
    near.sort(axis=1)
    n = near[i, np.argsort(er[i, near], axis=1, kind="stable")[:, :12]]
    nn = ref[n]
    assert nn.shape == (len(ev), 12) and (d.fold.to_numpy()[nn] != f).all()
    rows = []

    def stats(tag, stage, ii, jj, di):
        if not record or not len(ii):
            return
        delta = abs(x[ii] - x[jj])
        delta[:, 0] = np.minimum(delta[:, 0], tau - delta[:, 0])
        values = dict(zip(names, delta.T))
        values["distance"] = di
        if tag == "L":
            values["gap_s"] = (t[ii] - t[jj]) / 1e6
        for k, v in values.items():
            rows.append(
                [
                    f,
                    tag,
                    stage,
                    k,
                    len(ii),
                    len(np.unique(jj)),
                    np.unique(jj, return_counts=True)[1].max(),
                    len(set(day[ii])),
                    *np.percentile(v, [0, 25, 50, 75, 95, 100]),
                ]
            )

    stats("T", "12", np.repeat(ev, 12), nn.ravel(), er[i, n].ravel())
    ee = dist(ev, ev)
    masks = [candidates(ev), (flight[ev, None] == flight[ev]) & (t[ev, None] - t[ev] >= 5000000)]
    result = {}
    for tag, mask in zip("XL", masks):
        r, c = np.where(mask)
        stats(tag, "pool", ev[r], ev[c], ee[r, c])
        m = np.where(mask, ee, np.inf)
        j = m.argmin(1)
        dd = m.min(1)
        has = np.isfinite(dd)
        ok = dd <= cap
        for stage, use in [("nearest", has), ("pass", ok)]:
            stats(tag, stage, ev[use], ev[j[use]], dd[use])
        result[tag] = ev[j]
        result[tag + "dist"] = dd
        result[tag + "has"] = has
        result[tag + "ok"] = ok
    for tag, distances in [
        ("X", result["Xdist"]),
        ("XL", np.maximum(result["Xdist"], result["Ldist"])),
    ]:
        j = np.argsort(distances, kind="stable")[: (distances <= cap).sum() // 2]
        result[tag + "half"] = np.isin(ev, ev[j])
    return ev, nn, result, rows, [f, len(ref), len(ev), cap, *scale]


def build(d, x, record=True):
    nn = np.empty((len(d), 12), int)
    pairs = pd.DataFrame(index=d.index)
    rows = []
    scales = []
    with ThreadPoolExecutor(3) as pool:
        for ev, n, r, s, c in pool.map(lambda f: match(d, x, f, record), range(3)):
            nn[ev] = n
            for k, a in r.items():
                pairs.loc[ev, k] = a
            rows += s
            scales.append(c)
    if record:
        pd.DataFrame(
            rows,
            columns="fold donor stage feature n distinct max_reuse days min p25 median p75 p95 max".split(),
        ).to_csv("balance.csv", index=False)
        pd.DataFrame(scales, columns=["fold", "library", "evaluation", "cap", *names]).to_csv(
            "limits.csv", index=False
        )
    return nn, {
        k: pairs[k].to_numpy(
            dtype=int if k in ("X", "L") else float if k.endswith("dist") else bool
        )
        for k in pairs
    }


if __name__ == "__main__":
    d, y, u, ph, age = data()
    sel, x, a, old, ok2, info = history(d, y, u, ph, age)
    frame = d[sel].reset_index(drop=True)
    nn, r = build(frame, x[sel])
    np.savez(
        "local/locked.npz", sel=sel, x=x[sel], a=a[sel], old=old[sel], ok2=ok2[sel], nn=nn, **r
    )
    pd.DataFrame(info).to_csv("local/history.csv", index=False)
    print(
        pd.DataFrame(info).describe().loc[["min", "max", "mean"]],
        sel.sum(),
        r["Xok"].sum(),
        (r["Xok"] & r["Lok"]).sum(),
    )
