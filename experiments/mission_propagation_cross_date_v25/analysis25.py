from core25 import *
from beats import observations, decompose
from factorial import contrast


def paired(d, df, keys, cols, label):
    v = {
        n: g.set_index(["date", "flight", "seed", *keys])[cols].astype(float).sort_index()
        for n, g in df.groupby("model")
    }
    assert set(v) == set(models)
    assert all(
        t.index.equals(v["WD"].index) and t.index.is_unique and t.notna().all().all()
        for t in v.values()
    )
    terms = dict(
        A24=v["S24"] - v["F"],
        A4=v["S4"] - v["F4"],
        L0=v["WD4"] - v["WD"],
        LS=v["S4"] - v["S24"],
        LH=v["F4"] - v["F"],
        static24=v["WD"] - v["S24"],
        static4=v["WD4"] - v["S4"],
        total24=v["WD"] - v["F"],
        total4=v["WD4"] - v["F4"],
    )
    t = terms
    t["J_advance"] = t["A4"] - t["A24"]
    t["J_static"] = t["static4"] - t["static24"]
    t["J_total"] = t["total4"] - t["total24"]
    err = max(
        (t[j] - t[a] + t[b]).abs().values.max()
        for j, a, b in [
            ("J_advance", "LS", "LH"),
            ("J_static", "L0", "LS"),
            ("J_total", "L0", "LH"),
        ]
    )
    err = max(err, (t["J_total"] - t["J_advance"] - t["J_static"]).abs().values.max())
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
    # V22 contrast with scores.boot, 73 flights, no window resampling.
    contrast(z, idx, label)
    day = z.groupby(["date", *idx]).mean().reset_index()
    day["fold"] = day.date.map(d.r.set_index("date").fold.groupby(level=0).first())
    assert day.fold.notna().all()
    day.groupby(["fold", *idx])[cols].mean().to_csv(label + "_fold.csv.gz", float_format="%.10g")
    for key, count in [("date", 11), ("fold", 8)]:
        omitted = {}
        for u in sorted(day[key].unique()):
            remain = day[day[key] != u]
            assert remain.date.nunique() == count
            omitted[u] = remain.groupby(idx)[cols].mean()
        pd.concat(omitted, names=[key]).to_csv(
            label + "_omit_" + key + ".csv.gz", float_format="%.10g"
        )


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
    cols = "total mean2 sync residual line2 sync_after_line residual_after_line".split()
    rows = []
    checks = []
    for f in range(3):
        ix = indices(d, f)
        phase = phi[ix]
        y = np.concatenate(
            [
                np.load(pred(n, s, f))[:, :, 5:7].astype(float) - d.y[ix, 26:, 5:7]
                for n in models
                for s in SEEDS
            ],
            2,
        )
        y = np.pad(y, ((0, 0), (1, 0), (0, 0)))
        for k in [1, 2]:
            assert (phase[:, -1] >= 2 * np.pi * k).all()
            parts, check = decompose(phase, y, k)
            err = independent_beat(phase, y, parts, k)
            checks.append([f, *check, err])
            for (day, flight), j in d.r.iloc[ix].groupby(["date", "flight"]).indices.items():
                assert np.array_equal(ix[j], d.groups[day, flight])
                values = parts[j].mean(0).reshape(6, 3, 2, -1)
                for i, n in enumerate(models):
                    for si, s in enumerate(SEEDS):
                        for ai, axis in enumerate("pq"):
                            rows.append([day, flight, k, n, s, axis, *values[i, si, ai]])
    pd.DataFrame(
        checks,
        columns="fold beat windows min_nodes max_nodes cond cond_line closure crossing_fraction off_fraction mean_ms independent".split(),
    ).to_csv("coverage.csv", index=False)
    paired(
        d,
        pd.DataFrame(rows, columns=["date", "flight", "beat", "model", "seed", "axis", *cols]),
        ["beat", "axis"],
        cols,
        "beats",
    )


if __name__ == "__main__":
    d = Data("train")
    if sys.argv[1] == "beats":
        cycles(d)
    else:
        df = pd.concat(
            [pd.read_parquet(L / "old.parquet")] + [score(d, n, s) for n in new for s in SEEDS]
        )
        assert (
            len(df) == 73 * 56 * 18
            and df.groupby(["date", "flight", "band"]).n.nunique().max() == 1
        )
        paired(d, df, ["band"], m.metrics + ["p2", "q2"], "effects")
