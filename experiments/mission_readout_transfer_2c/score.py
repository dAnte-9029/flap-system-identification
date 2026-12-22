from pathlib import Path
import numpy as np
import pandas as pd

B2 = Path("../mission_harmonic_readout_2b")
groups = ["WD", "B", "C", "K", "Z", "F"]
pairs = "C-Z K-Z Z-F K-F WD-F WD-B B-C B-K B-Z WD-K WD-Z".split()


def direct_weights(g):
    w = np.empty(len(g))
    for day, positions in g.groupby("date").indices.items():
        flights = g.iloc[positions].groupby("flight").indices
        for j in flights.values():
            w[positions[j]] = 1 / (len(flights) * len(j) * g.date.nunique())
    return np.repeat(w / 5, 5)


def independent(d, y, member):
    train = direct_weights(d[d.fold != 0])
    held = direct_weights(d[d.fold == 0])
    data = np.load("local/independent.npz")
    pars = np.load("local/0_17.npz")
    preds = np.load("local/0_17_pred.npz")
    np.testing.assert_array_equal(data["y"], y[d.fold != 0].reshape(-1, 2))
    r = data["y"] - data["wd"]
    b = np.average(r, axis=0, weights=train)
    errors = []
    for k in "BCKZ":
        x = data[k]
        keep = np.any(x != x[0], axis=0)
        x = x[:, keep]
        center = np.average(x, axis=0, weights=train)
        scale = np.maximum(1e-9, np.sqrt(np.average((x - center) ** 2, axis=0, weights=train)))
        root = np.sqrt(train[:, None])
        U, s, Vh = np.linalg.svd(root * ((x - center) / scale), full_matrices=False)
        W = Vh.T @ ((s / (s * s + 0.01))[:, None] * (U.T @ (root * (r - b))))
        pred = preds["WD"] + b + ((data["eval" + k][:, keep] - center) / scale) @ W
        mse = held @ ((pred - y[d.fold == 0].reshape(-1, 2)) ** 2)
        errors.append(
            [
                k,
                abs(np.vstack([b, W]) - pars[k + "3"]).max(),
                abs(pred - preds[k]).max(),
                abs(mse - member.loc[(0, 17), [k + "_p", k + "_q"]].values).max(),
            ]
        )
    checks = pd.DataFrame(errors, columns=["group", "beta", "prediction", "mse"])
    assert checks.iloc[:, 1:].values.max() < 1e-8
    checks.to_csv("independent.csv", index=False)


def compare_bounds(member):
    old = pd.read_csv(B2 / "oracle_members.csv").set_index(["fold", "seed", "axis", "space"])
    gaps = []
    for (f, s), row in member.iterrows():
        for axis in "pq":
            e = {k: row[k + "_" + axis] for k in "CKZ"}
            L = {k: old.loc[(f, s, axis, k), "L"] for k in e}
            P = {k: e[k] - L[k] for k in e}
            assert min(P.values()) >= -1e-8
            for k in "CK":
                assert abs(e[k] - e["Z"] - (L[k] - L["Z"]) + P["Z"] - P[k]) < 1e-8
            for k in "CKZ":
                gaps.append([f, s, axis, k, e[k], L[k], P[k]])
    pd.DataFrame(gaps, columns=["fold", "seed", "axis", "group", "E", "L", "P"]).to_csv(
        "bound_gaps.csv", index=False
    )


def score():
    jobs = pd.read_csv("audit.csv")
    assert (
        set(zip(jobs.fold, jobs.seed)) == {(f, s) for f in range(3) for s in (17, 23, 42)}
        and len(jobs) == 9
    )
    raw = pd.read_csv("../mission_output/archive/train.csv.gz")
    sel = np.load(
        "../../../mission-response-persistence-2a/experiments/mission_response_persistence_2a/local/locked.npz"
    )["sel"]
    d = raw[sel].reset_index(drop=True)
    y = np.load("../mission_output/archive/train_y.npy", mmap_mode="r")[sel, 31:36, 5:7].astype(
        float
    )
    tables = []
    for job in jobs.itertuples():
        i = d.fold == job.fold
        g = d[i].reset_index(drop=True)
        assert len(g) == job.held
        with np.load(f"local/{job.fold}_{job.seed}_pred.npz") as p:
            errs = {k: ((p[k].reshape(-1, 5, 2) - y[i]) ** 2).mean(1) for k in groups}
        window = pd.DataFrame(
            {k + "_" + axis: e[:, j] for k, e in errs.items() for j, axis in enumerate("pq")}
        )
        days = window.groupby([g.date, g.flight]).mean().groupby(level=0).mean()
        for pair in pairs:
            l, r = pair.split("-")
            for a in ["_p", "_q"]:
                days[pair + a] = days[l + a] - days[r + a]
        tables.append(days.assign(seed=job.seed, fold=job.fold).reset_index())
    df = pd.concat(tables).set_index(["date", "fold", "seed"])
    assert df.index.is_unique and len(df) == 36
    member = df.groupby(level=["fold", "seed"]).mean()
    day = df.groupby(level="date").mean()
    fold = df.groupby(level="fold").mean()
    seed = df.groupby(level="seed").mean()
    for name, table in [("daily", day), ("folds", fold), ("seeds", seed), ("members", member)]:
        table.to_csv(name + ".csv")
    ref = pd.read_csv(B2 / "forecast_days.csv").set_index("date")
    old = pd.read_csv(B2 / "forecasts.csv").set_index(["axis", "arm"])
    checks = []
    for k in ["WD", "F"]:
        for a in "pq":
            col = k + "_" + a
            checks.append(
                [
                    k,
                    a,
                    abs(day[col] - ref[col]).max(),
                    abs(day[col].mean() - old.loc[(a, k), "mse"]),
                ]
            )
    assert np.max([r[2:] for r in checks]) <= 1e-8
    pd.DataFrame(checks, columns=["group", "axis", "max_daily", "overall"]).to_csv(
        "baseline_check.csv", index=False
    )
    independent(d, y, member)
    scores = []
    rows = []
    draws = np.random.default_rng(20261222).integers(12, size=(4000, 12))
    for a in "pq":
        wd = day["WD_" + a].mean()
        for k in groups:
            val = day[k + "_" + a].mean()
            scores.append([a, k, val, np.sqrt(val), wd - val, 1 - val / wd])
        for pair in pairs:
            col = pair + "_" + a
            v = day[col]
            lo, hi = np.percentile(v.values[draws].mean(1), [2.5, 97.5])
            omit = (v.sum() - v) / 11
            stable = (
                "right"
                if min(lo, fold[col].min(), omit.min()) > 0
                else "left"
                if max(hi, fold[col].max(), omit.max()) < 0
                else "uncertain"
            )
            rows.append(
                [
                    a,
                    pair,
                    v.mean(),
                    lo,
                    hi,
                    (v > 0).sum(),
                    v.idxmin(),
                    v.min(),
                    v.idxmax(),
                    v.max(),
                    omit.min(),
                    omit.max(),
                    stable,
                ]
            )
    pd.DataFrame(scores, columns="axis group mse rmse wd_gain fraction".split()).to_csv(
        "summary.csv", index=False
    )
    pd.DataFrame(
        rows,
        columns="axis pair mean lo hi positive_days min_day min max_day max omit_min omit_max stable".split(),
    ).to_csv("pairs.csv", index=False)
    compare_bounds(member)


if __name__ == "__main__":
    score()
