from match import *
from concurrent.futures import ProcessPoolExecutor


def forecasts(a, z, theta):
    m = a[z["nn"]].mean(1)
    delta = a - m
    coef = np.stack([m, a, m + delta[z["X"]], m + delta[z["L"]]], 2)
    return z["x"][:, None, None, 7:9] + np.einsum("nki,nija->nkja", B(theta), coef)


def measures(e):
    # weighted errors y minus prediction, node x arm x axis
    T, S, X, L = e.transpose(1, 0, 2)
    v, w = T - S, T - X
    dot = lambda a, b: (a * b).sum(0)
    t, s, x, l = (e * e).sum(0)
    av, aw, vv, ww = dot(T, v), dot(T, w), dot(v, v), dot(w, w)
    out = dict(T=t, S=s, X=x, L=l, G=t - s, M=x - s, R=l - s)
    err = max(abs(t - s - 2 * av + vv).max(), abs(x - s - 2 * (av - aw) - ww + vv).max())
    return out, dict(ev=av, ew=aw, vv=vv, ww=ww, align=av - aw), err


def beat(phi, err, k):
    grid = np.arange(51)
    lo, hi = (k - 1) * tau, k * tau
    a, b = np.interp([lo, hi], phi, grid)
    if k == 1:
        a = 1.0
    t = np.unique(np.r_[a, grid[(grid > a) & (grid < b)], b])
    assert len(t) >= 7 and phi[-1] >= hi
    j = np.maximum(2, np.ceil(t).astype(int))
    f = t - j + 1
    p = phi[j - 1] + f * (phi[j] - phi[j - 1])
    r = err[j - 2] + f[:, None, None] * (err[j - 1] - err[j - 2])
    wt = np.convolve(np.diff(t), [0.5, 0.5]) / (b - a)
    e = r.reshape(len(t), -1) * np.sqrt(wt[:, None])
    A = design((t - a) / (b - a) - 0.5, p) * np.sqrt(wt[:, None])
    cond = np.linalg.cond(A)
    assert cond < 100 and np.linalg.matrix_rank(A) == 6
    q = np.linalg.qr(A)[0]
    c = q.T @ e
    parts = [e, c[:2], c[2:], e - q @ c]
    closure = abs((e**2).sum(0) - sum((h**2).sum(0) for h in parts[1:])).max()
    return [h.reshape(-1, 4, 2) for h in parts], [(b - a) * 20, len(t), cond, closure]


def one(i):
    parts, audit = beat(phi[i], errors[i], 1)
    second, audit2 = beat(phi[i], errors[i], 2)
    alt, _ = beat(phi[i], older[i], 1)
    results = {}
    ident = 0
    for name, h in zip(
        ["total", "trend", "sync", "rest", "second", "fixed", "old", "oldsync"],
        [*parts, second[0], errors[i, 5:10] / np.sqrt(5), alt[0], alt[2]],
    ):
        values, extras, check = measures(h)
        ident = max(check, ident)
        if name in ("total", "sync"):
            values.update(extras)
        results[name] = values
    return results, [*audit, *audit2, ident]


def summarize(d, z, scores):
    ok = z["ok2"] & z["ok2"][z["nn"]].all(1)
    X = z["Xok"]
    both = X & z["Lok"]
    old = X & ok & ok[z["X"]]
    masks = dict(
        TS=np.ones(len(d), bool),
        TSX=X,
        TSXL=both,
        tightX=z["Xhalf"],
        tightXL=z["XLhalf"],
        gapX=old,
        gapXL=old & both & ok[z["L"]],
    )
    summary = []
    days = []
    for group, mask in masks.items():
        four = group.endswith("L")
        allowed = (
            ["T", "S", "G"]
            if group == "TS"
            else (["L", "R"] if four else []) + "T S X G M ev ew vv ww align".split()
        )
        cols = [
            (part, key, axis)
            for part, v in scores.items()
            if (
                part in ("total", "sync")
                or (
                    part.startswith("old")
                    if group.startswith("gap")
                    else group.startswith("TS") and not part.startswith("old")
                )
            )
            for key in v
            if key in allowed
            for axis in "pq"
        ]
        table = pd.DataFrame(
            {j: scores[h][k][mask, "pq".index(a)] for j, (h, k, a) in enumerate(cols)}
        )
        meta = d.loc[mask, ["date", "flight", "fold"]].reset_index(drop=True)
        flight = table.groupby([meta.date, meta.fold, meta.flight]).mean()
        day = flight.groupby(level=[0, 1]).mean()
        fold = day.groupby(level=1).mean()
        n = len(day)
        draws = np.random.default_rng(20261222).integers(n, size=(4000, n))
        boot = np.eye(n)[draws].mean(1) @ day.values
        ci = np.percentile(boot, [2.5, 97.5], axis=0)
        omit = (day.sum() - day) / (n - 1)
        for j, (part, key, axis) in enumerate(cols):
            avg = day[j].mean()
            rmse = (
                np.sqrt(avg)
                if key in ("T", "S", "X", "L") and part in ("total", "fixed", "second", "old")
                else np.nan
            )
            summary.append(
                [
                    group,
                    part,
                    axis,
                    key,
                    mask.sum(),
                    len(flight),
                    n,
                    avg,
                    *ci[:, j],
                    rmse,
                    (flight[j] > 0).sum(),
                    (day[j] > 0).sum(),
                    *fold[j].reindex(range(3)),
                    omit[j].min(),
                    omit[j].max(),
                ]
            )
            days.extend(
                [group, part, axis, key, date, f, value] for (date, f), value in day[j].items()
            )
    pd.DataFrame(
        summary,
        columns="group part axis metric windows flights days mean lo hi rmse positive_flights positive_days fold0 fold1 fold2 omit_min omit_max".split(),
    ).to_csv("summary.csv", index=False, float_format="%.12g")
    pd.DataFrame(days, columns="group part axis metric date fold value".split()).to_csv(
        "daily.csv", index=False, float_format="%.12g"
    )
    return masks


if __name__ == "__main__":
    raw, y, u, ph, age = data()
    z = dict(np.load("local/locked.npz"))
    s = z["sel"]
    d = raw[s].reset_index(drop=True)
    theta = predict(ph[s, 25], u[s], d.fold.values)
    pred = forecasts(z["a"], z, theta)
    phi = np.unwrap(ph[s, 25:, 0]) - ph[s, 25:26, 0]
    assert ((np.diff(phi) > 0) & (np.diff(phi) < np.pi)).all() and (ph[s, 25:, 1] > 0).all()
    assert ((age[s] >= 0) & (age[s] <= 0.06)).all() and np.isfinite(y[s]).all()
    errors = y[s, 26:, None, 5:7] - pred
    older = y[s, 26:, None, 5:7] - forecasts(z["old"], z, theta)
    with ProcessPoolExecutor(24) as pool:
        rows, checks = zip(*pool.map(one, range(len(d)), chunksize=32))
    scores = {
        h: {k: np.stack([r[h][k] for r in rows]) for k in values} for h, values in rows[0].items()
    }
    quality = pd.DataFrame(
        checks, columns="ms nodes cond closure ms2 nodes2 cond2 closure2 identity".split()
    )
    assert quality[["closure", "closure2", "identity"]].max().max() < 1e-11
    quality.describe().to_csv("quality.csv")
    masks = summarize(d, z, scores)
    hist = pd.read_csv("local/history.csv")
    cov = raw[["fold", "date", "flight"]].assign(
        raw=1, history=hist.grid_history, fit=hist.fit_history, selected=s
    )
    for k, m in dict(
        Xcandidate=z["Xhas"],
        Lcandidate=z["Lhas"],
        Lpass=z["Lok"],
        first=masks["TS"],
        second=masks["TS"],
        fixed=masks["TS"],
        **masks
    ).items():
        cov[k] = 0
        cov.loc[s, k] = m.astype(int)
    for i in [1, 2, 3]:
        cov.groupby(["fold", "date", "flight"][:i]).sum(numeric_only=True).to_csv(
            ["", "folds", "dates", "coverage"][i] + ".csv"
        )
    np.savez(
        "local/results.npz", **{h + "_" + k: v for h, r in scores.items() for k, v in r.items()}
    )
