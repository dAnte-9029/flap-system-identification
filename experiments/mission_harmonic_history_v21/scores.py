from mission21 import *


def collect(names, folds):
    parts = [pd.read_parquet(L / "E0.parquet")]
    for split, models in [("dev", names), ("train", folds)]:
        d = Data(split)
        for name in models:
            path = L / f"score_{split}_{name}.parquet"
            if not path.exists():
                df = pd.concat([d.score(d.pred(name, s), name, s) for s in SEEDS])
                df.to_parquet(path)
            parts.append(pd.read_parquet(path))
    return pd.concat(parts, ignore_index=True)


def boot(index):
    """Draw dates and then flights. Pool repeated draws of one date via multinomial counts."""
    days = index.get_level_values("date")
    g = [np.flatnonzero(days == d) for d in sorted(set(days))]
    rng = np.random.default_rng(20261202)
    counts = rng.multinomial(len(g), np.ones(len(g)) / len(g), 4000)
    weights = np.zeros((4000, len(index)))
    for j, ix in enumerate(g):
        weights[:, ix] = rng.multinomial(counts[:, j] * len(ix), np.ones(len(ix)) / len(ix)) / (
            len(g) * len(ix)
        )
    np.testing.assert_allclose(weights.sum(1), 1)
    return weights


def contrasts(df, final):
    result = []
    for (split, band), f in df[df.band.isin(bands)].groupby(["split", "band"]):
        table = f.groupby(["date", "flight", "model"])[metrics].mean().unstack()
        assert not table.isna().any().any()
        wt = boot(table.index)
        seeds = f.groupby(["model", "seed", "date"])[metrics].mean().groupby(["model", "seed"]).mean()
        arms = f.model.unique()
        days = table.groupby("date").mean()
        day_models = {n: days.xs(n, axis=1, level=1) for n in arms}
        flights = {n: table.xs(n, axis=1, level=1) for n in arms}
        means = {n: day_models[n].mean() for n in arms}
        for name in arms:
            a = flights[name]
            refs = ["B0", "B1", "B3", "B4"]
            if name == final or name.startswith(("M5_", "M10", "M11", "M12", "M8", "M9")):
                refs = list(arms)
            if name.startswith("M14"):
                refs += ["M14_T3", "M14M4_T3", "M14M7_T3", "M14FixedDelta_T3", "M13_T3", "M5_T3"]
            if name.startswith("M4_"):
                refs += ["M3_T2", "M4_T1", "M4_T2"]
            for ref in sorted(set(refs) & set(arms) - {name}):
                b = flights[ref]
                delta = b - a
                day = day_models[ref] - day_models[name]
                gain = day.mean()
                pct = 100 * gain / means[ref]
                lo, hi = np.percentile(wt @ delta.to_numpy(), [2.5, 97.5], axis=0)
                wins = (seeds.loc[ref] > seeds.loc[name]).sum()
                nd = (day > 0).sum()
                nf = (delta > 0).sum()
                for j, col in enumerate(metrics):
                    result.append(
                        [
                            split,
                            band,
                            name,
                            ref,
                            col,
                            gain[col],
                            pct[col],
                            lo[j],
                            hi[j],
                            nd[col],
                            nf[col],
                            wins[col],
                        ]
                    )
    pd.DataFrame(
        result,
        columns="split band model reference metric gain percent low high dates flights seeds".split(),
    ).to_csv("paired.csv.gz", index=False)


def show(df):
    a = reduce(df)[2]
    print(
        a[a.index.get_level_values("band").isin(bands)][["speed", "rate"]].unstack().round(5).to_string()
    )
    print(a.xs("120-200", level="band")[["p", "q", "r"]])


if __name__ == "__main__":
    names = sys.argv[2:]
    folds = [a for a in names if (L / f"{a}_17_fold0.npy").exists()]
    df = collect(names, folds)
    show(df)
    if sys.argv[1] != "preview":
        df.to_csv(
            "flights.csv.gz",
            index=False,
            float_format="%.9g",
            compression={"method": "gzip", "compresslevel": 2},
        )
        for f, tab in zip(["dates.csv.gz", "seeds.csv", "summary.csv"], reduce(df)):
            tab.to_csv(f, float_format="%.10g")
        contrasts(df, sys.argv[1])
