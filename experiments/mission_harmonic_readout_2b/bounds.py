"""Label-assisted in-sample bounds only. No fitted coefficient is retained."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.linalg import lstsq
from inputs import SEEDS

EPS = 1e-8


def projection(A, w, r, main):
    # Scale columns after removing exact constants. SVD handles duplicates.
    assert np.all(A[:, 0] == 1) and abs(w.sum() - 1) < 1e-12
    a = A[:, np.ptp(A, axis=0) > 0]
    center = a - w @ a
    root = np.sqrt(w[:, None])
    x = root * center
    x = np.column_stack([root, x / np.linalg.norm(x, axis=0)])
    y = root * r
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    rank, alt = [int((s > tol * s[0]).sum()) for tol in (1e-10, 1e-12)]
    q = u[:, :rank]
    coef = q.T @ y
    wd = (y * y).sum(0)
    L = wd - (coef**2).sum(0)
    resid = y - q @ coef
    ortho = abs(x.T @ resid).max()
    energy = abs((resid**2).sum(0) - L).max()
    diff = ((u[:, rank:alt].T @ y) ** 2).sum(0)
    direct = np.nan
    if main:
        # Independent pivoted QR least squares with both axes as RHS where shared.
        beta = lstsq(x, y, cond=1e-10, lapack_driver="gelsy")[0]
        direct = abs(((y - x @ beta) ** 2).sum(0) - L).max()
        assert direct < EPS, direct
    assert max(ortho, energy) < EPS and (L <= wd + EPS).all() and (L >= -EPS).all()
    return L, diff, dict(rank=rank, rank12=alt, orthogonal=ortho, energy=energy, direct=direct), q


def solve(job):
    f, s, omit = job
    fold = d.fold == f
    g = d[fold]
    keep = (g.date != omit).to_numpy()
    g = g[keep]
    dates = g.date.nunique()
    assert dates == 4 - int(bool(omit))
    count = g.groupby("flight").flight.transform("size")
    flights = g.groupby("date").flight.transform("nunique")
    w = np.repeat(1 / (dates * flights * count * 5).to_numpy(), 5)
    flatten = lambda a: a[keep].reshape(len(w), -1).astype(float)
    with np.load(f"local/{f}_{s}.npz") as data:
        wd, F, local = [flatten(data[k]) for k in ["WD", "F", "local"]]
    r = flatten(labels[fold]) - wd
    E = w @ (r * r)
    EF = w @ ((flatten(labels[fold]) - F) ** 2)
    T, S, M, K, mu, psi, C, Z, neg = [
        flatten(wave[k][fold]) for k in ["T", "S", "M", "K", "mu", "psi", "C", "Z", "minus"]
    ]
    B = np.column_stack([np.ones(len(w)), wd, local, psi, mu])
    assert B.shape[1] == 40
    full = np.column_stack([B, T, S, K, C, Z, neg])
    assert full.shape[1] == 194
    rows = []

    def record(name, A, axes):
        L, diff, checks, q = projection(A, w, r[:, axes], name in ("mix", "all"))
        for j, ax in enumerate(axes):
            rows.append(
                dict(
                    fold=f,
                    seed=s,
                    omit=omit,
                    axis="pq"[ax],
                    space=name,
                    columns=A.shape[1],
                    WD=E[ax],
                    F=EF[ax],
                    L=L[j],
                    delta=L[j] - EF[ax],
                    gain=E[ax] - L[j],
                    change12=diff[j],
                    **checks,
                )
            )
        return q

    q = record("all", full, [0, 1])
    root = np.sqrt(w[:, None])
    # Every subspace is a literal subset of full. Check inclusion numerically too.
    inc = 0

    def sub(name, A, axes):
        nonlocal inc
        assert all(any(np.array_equal(col, c) for c in full.T) for col in A.T)
        z = A * root
        inc = max(inc, np.linalg.norm(z - q @ (q.T @ z), axis=0).max())
        record(name, A, axes)

    for j in range(2):
        mix = np.column_stack([np.ones(len(w)), wd[:, j], T[:, j], S[:, j]])
        assert abs(mix @ np.array([0, 0, 0.5, 0.5]) - M[:, j]).max() < EPS
        sub("mix", mix, [j])
        assert rows[-1]["L"] <= w @ ((r[:, j] + wd[:, j] - M[:, j]) ** 2) + EPS
    if not omit:
        for k, a in [("K", K), ("C", C), ("Z", Z)]:
            sub(k, np.column_stack([B, a]), [0, 1])
    assert inc < EPS, inc
    for row in rows:
        row["inclusion"] = inc
        assert row["L"] + EPS >= rows["pq".index(row["axis"])]["L"]
    return rows


def summarize(df):
    allrows = df[df.omit == ""].copy()
    allrows.to_csv("oracle_members.csv", index=False)
    main = allrows[allrows.space.isin(["mix", "all"])]
    group = ["axis", "space"]
    cols = ["WD", "F", "L", "delta", "gain"]
    for name in ["fold", "seed"]:
        allrows.groupby([*group, name])[cols].mean().to_csv(f"oracle_{name}s.csv")
    tbl = allrows.groupby(group)
    means = tbl[cols].mean()
    means["rank_min"] = tbl["rank"].min()
    means["rank_max"] = tbl["rank"].max()
    stable = pd.read_csv("forecast_contrasts.csv").query("pair=='WD-F'").set_index("axis")
    truth = pd.read_csv("forecasts.csv").set_index(["axis", "arm"])
    for (axis, k), row in means.iterrows():
        for arm in ("WD", "F"):
            assert abs(row[arm] - truth.loc[(axis, arm), "mse"]) < EPS
        if stable.loc[axis, "lo"] > 0 and row.WD > row.F:
            means.loc[(axis, k), "ratio"] = row.gain / (row.WD - row.F)
    means.to_csv("oracle.csv")
    cz = allrows.pivot(index=["axis", "fold", "seed"], columns="space", values="L")
    (cz.C - cz.Z).rename("L_C_minus_L_Z").to_csv("oracle_alignment.csv")
    deleted = []
    for date, f in d.groupby("date").fold.first().items():
        rest = main[main.fold != f].groupby(group)[cols].mean()
        updated = df[df.omit == date].groupby(group)[cols].mean()
        assert len(updated) == 4
        deleted.append(((8 * rest + 3 * updated) / 11).assign(omit=date))
    pd.concat(deleted).to_csv("oracle_delete.csv")
    print(means.to_string())
    print(df[["change12", "orthogonal", "energy", "direct", "inclusion"]].max())
    print("rank differences", sum(df["rank"] != df.rank12))
    df.groupby(["axis", "space", df.omit.ne("").rename("deletion")]).agg(
        n=("L", "size"),
        rank_changed=("rank12", lambda x: (x != df.loc[x.index, "rank"]).sum()),
        **{k: (k, "max") for k in ["change12", "orthogonal", "energy", "direct", "inclusion"]},
    ).to_csv("numerics.csv")


if __name__ == "__main__":
    d = pd.read_csv("local/d.csv")
    labels = np.load("local/labels.npy")
    wave = dict(np.load("local/wave.npz"))
    jobs = [
        (f, s, date)
        for f in range(3)
        for s in SEEDS
        for date in ["", *d[d.fold == f].date.unique()]
    ]
    with ProcessPoolExecutor(22) as pool:
        summarize(pd.DataFrame(sum(pool.map(solve, jobs), [])))
