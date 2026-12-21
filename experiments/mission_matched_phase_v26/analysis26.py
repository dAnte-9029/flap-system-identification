from core26 import *
from beats import observations, decompose
from factorial import contrast


def paired(df, keys, cols, label):
    df["flight"] = df.flight.map(codes)
    assert df.flight.notna().all() and df.flight.nunique() == 34
    v = {
        n: g.set_index(["date", "flight", "seed", *keys])[cols].astype(float).sort_index()
        for n, g in df.groupby("model")
    }
    assert set(v) == set(models)
    assert all(
        t.index.equals(v["F24"].index) and t.index.is_unique and t.notna().all().all()
        for t in v.values()
    )
    terms = {}
    for k in ["24", "4"]:
        a, b, c, e = [v[n] for n in ["S" + k, "F" + k, "S" + k + "d", "F" + k + "d"]]
        for key, value in zip("ARUV", [a - b, c - e, a - c, b - e]):
            terms[key + k] = value
    t = terms
    t["J_old"] = t["A4"] - t["A24"]
    t["J_matched"] = t["R4"] - t["R24"]
    t["L_static"] = v["S4d"] - v["S24d"]
    t["L_rotated"] = v["F4d"] - v["F24d"]
    t["U_diff"] = t["U4"] - t["U24"]
    t["V_diff"] = t["V4"] - t["V24"]
    t["J_diff"] = t["J_old"] - t["J_matched"]
    errors = [t["A" + k] - t["R" + k] - t["U" + k] + t["V" + k] for k in ["24", "4"]]
    errors.extend(
        [t["J_matched"] - t["L_static"] + t["L_rotated"], t["J_diff"] - t["U_diff"] + t["V_diff"]]
    )
    err = max(x.abs().values.max() for x in errors)
    print(label, "identity", err, flush=True)
    assert err < 1e-14
    if label == "beats":
        close = max(
            (z.total - z[a] - z[b] - z[c]).abs().max()
            for z in terms.values()
            for a, b, c in [
                ("mean2", "sync", "residual"),
                ("line2", "sync_after_line", "residual_after_line"),
            ]
        )
        assert close < 1e-12
        print("paired closure", close)
    raw = pd.concat(v, names=["model"])
    raw.to_csv(label + "_groups.csv.gz", float_format="%.10g")
    member = (
        raw.groupby(["model", *keys, "seed", "date"])
        .mean()
        .groupby(["model", *keys, "seed"])
        .mean()
    )
    member.to_csv(label + "_members.csv", float_format="%.10g")
    member.groupby(["model", *keys]).mean().to_csv(
        "means.csv" if label == "effects" else "energy.csv", float_format="%.10g"
    )
    z = pd.concat(t, names=["term"])
    idx = ["term", *keys]
    # V22 contrast with scores.boot, 34 flights, no window resampling.
    contrast(z, idx, label)
    day = z.groupby(["date", *idx]).mean().reset_index()
    omit = {}
    for date in sorted(day.date.unique()):
        remain = day[day.date != date]
        assert remain.date.nunique() == 4
        omit[date] = remain.groupby(idx)[cols].mean()
    pd.concat(omit, names=["date"]).to_csv(label + "_omit.csv.gz", float_format="%.10g")


def independent_beat(phi, e, expected, k):
    maximum = 0
    for j in np.linspace(0, len(phi) - 1, 96, dtype=int):
        x, y = phi[j], e[j]
        lo, hi = (k - 1) * 2 * np.pi, k * 2 * np.pi
        a, b = np.interp([lo, hi], x, np.arange(51))
        t = np.r_[a, np.flatnonzero((x > lo) & (x < hi)), b]
        p = np.interp(t, np.arange(51), x)
        z = np.column_stack([np.interp(t, np.arange(51), col) for col in y.T])
        w = np.diff(np.r_[a, (t[:-1] + t[1:]) / 2, b])[:, None] / (b - a)
        parts = [(w * z * z).sum(0)]
        for trend in [False, True]:
            base = [np.ones_like(t)] + ([t] if trend else [])

            def fit(cols):
                X = np.column_stack(cols)
                return X @ np.linalg.lstsq(X * np.sqrt(w), z * np.sqrt(w), rcond=None)[0]

            mean = fit(base)
            full = fit(base + [np.sin(p), np.cos(p), np.sin(2 * p), np.cos(2 * p)])
            parts.extend([(w * u * u).sum(0) for u in (mean, full - mean, z - full)])
        maximum = max(maximum, abs(np.stack(parts, 1) - expected[j]).max())
    assert maximum < 1e-12
    return maximum


def cycles(d):
    phi = observations(d)
    y = np.stack(
        [
            np.load(pred(n, s))[:, :, 5:7].astype(float) - d.y[:, 26:, 5:7]
            for n in models
            for s in SEEDS
        ],
        axis=2,
    )
    y = np.pad(y.reshape(len(y), 50, -1), ((0, 0), (1, 0), (0, 0)))
    cols = "total mean2 sync residual line2 sync_after_line residual_after_line".split()
    out = []
    checks = []
    for k in [1, 2]:
        parts, check = decompose(phi, y, k)
        checks.append([*check, independent_beat(phi, y, parts, k)])
        for (day, flight), idx in d.groups.items():
            values = parts[idx].mean(0).reshape(len(models), 3, 2, -1)
            for j, n in enumerate(models):
                for si, s in enumerate(SEEDS):
                    for ai, axis in enumerate("pq"):
                        out.append([day, flight, k, n, s, axis, *values[j, si, ai]])
    pd.DataFrame(
        checks,
        columns="beat windows min_nodes max_nodes cond cond_line closure crossing_fraction off_fraction mean_ms independent".split(),
    ).to_csv("coverage.csv", index=False)
    paired(
        pd.DataFrame(out, columns=["date", "flight", "beat", "model", "seed", "axis", *cols]),
        ["beat", "axis"],
        cols,
        "beats",
    )


if __name__ == "__main__":
    d = Data("dev")
    codes = flight_codes(d)
    if sys.argv[1] == "beats":
        cycles(d)
    else:
        df = pd.concat(
            [pd.read_parquet(L / "old.parquet")] + [score(d, n, s) for n in new for s in SEEDS]
        )
        assert (
            len(df) == 34 * 56 * 24
            and df.groupby(["date", "flight", "band"]).n.nunique().max() == 1
        )
        support = df[["date", "flight", "n"]].drop_duplicates().copy()
        support["flight"] = support.flight.map(codes)
        support.to_csv("support.csv", index=False)
        paired(df, ["band"], m.metrics + ["p2", "q2"], "effects")
