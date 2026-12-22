"""Scalar spot checks with separate LS, clock convolution and integration."""
import numpy as np
import pandas as pd
from audit import archive, Path
import json

z = dict(np.load("local/locked.npz"))
r = pd.read_csv(archive / "train.csv.gz")[z["sel"]].reset_index(drop=True)
p = np.load("local/grid.npz")["ph"][z["sel"], :, 0]
u = np.load(archive / "train_u.npy")[z["sel"]].astype(float)
y = np.load(archive / "train_y.npy")[z["sel"], :, 5:7].astype(float)
clocks = json.loads(Path("local/clocks.json").read_text())
scores = dict(np.load("local/results.npz"))
both = z["Xok"] & z["Lok"]


def waves(t):
    return np.column_stack([np.cos(t), np.sin(t), np.cos(2 * t), np.sin(2 * t)])


def fit(i):
    A = np.c_[np.ones(16), np.arange(16) - 7.5, waves(p[i, 8:24])]
    return np.linalg.lstsq(A, y[i, 8:24], rcond=None)[0]


def distance(i):
    dx = z["x"] - z["x"][i]
    dx[:, 0] = np.angle(np.exp(1j * dx[:, 0]))
    sd = z["x"][r.fold != r.fold[i]].std(0)
    sd[0] = np.pi
    return np.sqrt(sum(g.mean(1) for g in np.split((dx / sd) ** 2, [1, 2, 4, 7, 10], axis=1)))


def template(i):
    d = distance(i)
    best = (
        r.assign(dist=d).query("fold!=@f").sort_values("dist").drop_duplicates("flight").index[:12]
    )
    assert set(best) == set(z["nn"][i])
    return np.mean([fit(j)[2:] for j in best], 0)


maximum = 0
sample = np.flatnonzero(both)[np.linspace(0, both.sum() - 1, 60, dtype=int)]
for i in sample:
    f = r.fold[i]
    d = distance(i)
    for k, mask in [
        ("X", (r.date == r.date[i]) & (r.flight != r.flight[i])),
        ("L", (r.flight == r.flight[i]) & (r.t_us <= r.t_us[i] - 5000000)),
    ]:
        assert np.argmin(np.where(mask, d, np.inf)) == z[k][i]
    m = template(i)
    cs = [m, fit(i)[2:]]
    for j in [z["X"][i], z["L"][i]]:
        cs.append(m + fit(j)[2:] - template(j))
    c = clocks[f]
    delay = int(c["delay"])
    pole = c["p"]
    demand = c["bias"] + c["gain"] * u[i, 26 - delay : 76 - delay, 2]
    hz = z["x"][i, 1] * pole ** np.arange(51)
    hz[1:] += np.convolve(demand, (1 - pole) * pole ** np.arange(50))[:50]
    theta = p[i, 25] + np.cumsum(np.pi * 0.02 * (hz[1:] + hz[:-1]))
    delta = np.angle(np.exp(1j * np.diff(p[i, 25:])))
    phase = delta.cumsum()
    steps = np.arange(1, 51)
    for arm, a in zip("TSXL", cs):
        error = y[i, 26:] - fit(i)[0] - waves(theta) @ a
        for k in [1, 2]:
            start, end = np.interp(2 * np.pi * np.array([k - 1, k]), phase, steps)
            t = np.r_[start, steps[(steps > start) & (steps < end)], end]
            e = np.stack([np.interp(t, steps, col) for col in error.T], 1)
            w = np.diff(np.r_[start, (t[1:] + t[:-1]) / 2, end])[:, None] / (end - start)
            A = np.c_[np.ones(len(t)), t, waves(np.interp(t, steps, phase))]

            def proj(A):
                return A @ np.linalg.lstsq(A * np.sqrt(w), e * np.sqrt(w), rcond=None)[0]

            line, full = proj(A[:, :2]), proj(A)
            parts = (
                dict(total=e, trend=line, sync=full - line, rest=e - full)
                if k == 1
                else dict(second=e)
            )
            for h, part in parts.items():
                maximum = max(maximum, abs((w * part**2).sum(0) - scores[h + "_" + arm][i]).max())
print("60 windows, both beats, four arms, max error", maximum)
assert maximum < 1e-11
summary = pd.read_csv("summary.csv")
err = 0
balance = []
for name, mask in [("TSX", z["Xok"]), ("TSXL", both)]:
    g = r[mask]
    weight = 1 / (
        g.groupby("flight").flight.transform("size")
        * g.groupby("date").flight.transform("nunique")
        * 12
    )
    for h in ("total", "sync"):
        for metric, arm in zip("GMR", "TXL"):
            if arm not in name:
                continue
            values = (scores[h + "_" + arm] - scores[h + "_S"])[mask]
            expected = (
                summary.query("group==@name and part==@h and metric==@metric")
                .sort_values("axis")["mean"]
                .values
            )
            err = max(err, abs(weight.to_numpy() @ values - expected).max())
    for arm in name[2:]:
        j = z[arm][mask]
        freq = np.unique(j, return_counts=True)[1]
        for key, value in dict(
            distance=z[arm + "dist"][mask],
            abs_seconds=abs(g.t_us.values - r.t_us.values[j]) / 1e6 if arm == "L" else None,
            config_same=(g.config.values == r.config.values[j]).astype(float),
            task_same=(g.task.values == r.task.values[j]).astype(float),
        ).items():
            if value is not None:
                balance.append(
                    [
                        name,
                        arm,
                        key,
                        len(j),
                        len(freq),
                        max(freq),
                        np.mean(value),
                        *np.percentile(value, [0, 50, 95, 100]),
                    ]
                )
pd.DataFrame(
    balance, columns="support donor item n distinct max_reuse mean min median p95 max".split()
).to_csv("reuse.csv", index=False)
print("direct weighting macro error", err)
assert err < 1e-11
