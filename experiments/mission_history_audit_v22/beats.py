from factorial import contrast
from audit22 import *


def observations(d):
    phase = np.empty((len(d.r), 51))
    for key, i in d.r.groupby("key").indices.items():
        r = d.r.iloc[i]
        with np.load(v16.GRID_CACHE / (key + ".npz")) as z:
            j = r.idx.to_numpy()[:, None] + np.arange(51)
            np.testing.assert_array_equal(
                z["time"][j], r.t_us.to_numpy()[:, None] + 20000 * np.arange(51)
            )
            np.testing.assert_array_equal(z["phase"][j[:, 0]], d.phase[i])
            np.testing.assert_allclose(z["ref"][j[:, :-1]], d.u[i, 26:], atol=1e-6)
            phase[i] = z["phase"][j, 0]
    u = np.unwrap(phase)
    inc = np.diff(u)
    print("increments", inc.min(), inc.max())
    assert np.isfinite(u).all() and inc.min() > 0 and inc.max() < np.pi
    return u - u[:, :1]


def decompose(phi, y, k):
    # Clip every grid node to the beat. Repeated boundary nodes have zero-length intervals.
    a = (k - 1) * 2 * np.pi
    x = phi.clip(a, a + 2 * np.pi)
    j = (phi < a).sum(1)
    l = (phi < a + 2 * np.pi).sum(1)
    assert (l < 51).all()
    ix = np.clip(np.maximum(j[:, None], np.minimum(l[:, None], np.arange(51))), 1, 50)
    i = np.arange(len(phi))[:, None]
    f = (x - phi[i, ix - 1]) / (phi[i, ix] - phi[i, ix - 1])
    t = ix - 1 + f
    steps = np.diff(t)
    w = (np.pad(steps, ((0, 0), (0, 1))) + np.pad(steps, ((0, 0), (1, 0)))) / 2
    duration = t[:, -1] - t[:, 0]
    w /= duration[:, None]
    roots = np.sqrt(w[:, :, None])
    e = (y[i, ix - 1] + f[:, :, None] * (y[i, ix] - y[i, ix - 1])) * roots
    const = np.ones_like(x)
    harmonics = [np.cos(x), np.sin(x), np.cos(2 * x), np.sin(2 * x)]
    total = (e**2).sum(1)
    parts = [total]
    condition = []
    for trend in [False, True]:
        basis = [const] + ([(t - t[:, :1]) / duration[:, None] - 0.5] if trend else []) + harmonics
        b = np.stack(basis, 2) * roots
        cond = np.linalg.cond(b)
        assert np.all(cond < 100) and np.all(np.linalg.matrix_rank(b) == len(basis))
        condition.append(cond.max())
        q = np.linalg.qr(b)[0]
        coef = q.transpose(0, 2, 1) @ e
        r = 1 + int(trend)
        parts.extend(
            [(coef[:, :r] ** 2).sum(1), (coef[:, r:] ** 2).sum(1), ((e - q @ coef) ** 2).sum(1)]
        )
    err = max(abs(total - sum(parts[j : j + 3])).max() for j in [1, 4])
    n = (steps > 0).sum(1) + 1
    assert n.min() >= 8 and err < 1e-12
    off = np.maximum(t[:, -1] - np.maximum(25, t[:, 0]), 0) / duration
    print(
        k,
        len(n),
        n.min(),
        n.max(),
        condition,
        err,
        (off > 0).mean(),
        off.mean(),
        duration.mean() * 20,
    )
    return np.stack(parts, 2), [
        k,
        len(n),
        n.min(),
        n.max(),
        *condition,
        err,
        (off > 0).mean(),
        off.mean(),
        duration.mean() * 20,
    ]


if __name__ == "__main__":
    d = Data("dev")
    phi = observations(d)
    y = np.stack(
        [
            np.load(pred(n, s))[:, :, 5:7].astype(float) - d.y[:, 26:, 5:7]
            for n in names
            for s in SEEDS
        ],
        axis=2,
    )
    y = np.pad(y.reshape(len(y), 51 - 1, -1), ((0, 0), (1, 0), (0, 0)))
    cols = "total mean2 sync residual line2 sync_after_line residual_after_line".split()
    out = []
    checks = []
    for k in [1, 2]:
        parts, check = decompose(phi, y, k)
        checks.append(check)
        for (day, flight), idx in d.groups.items():
            values = parts[idx].mean(0).reshape(len(names), 3, 2, -1)
            for j, n in enumerate(names):
                for si, s in enumerate(SEEDS):
                    for ai, axis in enumerate("pq"):
                        out.append([day, flight, k, n, s, axis, *values[j, si, ai]])
    pd.DataFrame(
        checks,
        columns="beat windows min_nodes max_nodes cond cond_line closure crossing_fraction off_fraction mean_ms".split(),
    ).to_csv("coverage.csv", index=False)
    df = pd.DataFrame(out, columns=["date", "flight", "beat", "model", "seed", "axis", *cols])
    df.groupby(["beat", "axis", "model", "date"])[cols].mean().groupby(
        ["beat", "axis", "model"]
    ).mean().to_csv("energy.csv")
    v = {
        n: g.set_index(["date", "flight", "beat", "seed", "axis"])[cols]
        for n, g in df.groupby("model")
    }
    gains = {
        a + "-" + b: v[a] - v[b] for a, b in [("W", "WH"), ("WD", "F"), ("S", "F"), ("C", "F")]
    }
    tab = contrast(pd.concat(gains, names=["pair"]), ["beat", "axis", "pair"], "beats")
    print(tab["mean"].unstack("metric").round(6).to_string())
