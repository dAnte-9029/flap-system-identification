from audit22 import *


def contrast(rows, keys, file):
    # columns contain measured outcomes. Index ensures one row per pair.
    assert rows.index.is_unique and not rows.isna().any().any()
    flight = rows.groupby(["date", "flight"] + keys).mean()
    day = flight.groupby(["date"] + keys).mean()
    seed = rows.groupby(["seed", "date"] + keys).mean().groupby(["seed"] + keys).mean()
    for unit, table in [("flight", flight), ("date", day), ("seed", seed)]:
        table.to_csv(file + "_" + unit + ".csv.gz", float_format="%.10g")
    f = flight.unstack(keys)
    assert f.notna().all().all()
    lo, hi = np.percentile(boot(f.index) @ f.values, [2.5, 97.5], axis=0)
    out = pd.DataFrame({"mean": f.groupby("date").mean().mean(), "lo": lo, "hi": hi})
    for unit, table in [("flight", flight), ("date", day), ("seed", seed)]:
        out[unit + "s"] = (table.unstack(keys) > 0).sum()
    out.index.names = ["metric"] + keys
    out.to_csv(file + ".csv.gz", float_format="%.10g")
    return out


def main():
    d = Data("dev")
    old = pd.read_parquet(L22 / "prior.parquet")
    rows = []
    for n in ["W", "WD", "WH", "F", "S", "C"]:
        for s in SEEDS:
            y = np.load(pred(n, s))
            assert y.shape == d.y[:, 26:].shape and np.isfinite(y).all()
            tab = (
                d.score(y, "WH", s)
                if n == "WH"
                else old[(old.model == names[n]) & (old.seed == s)].copy()
            )
            tab["model"] = n
            e = (y[:, :, 5:7].astype(float) - d.y[:, 26:, 5:7]) ** 2
            vals = []
            for (date, flight), i in d.groups.items():
                z = e[i].mean(0)
                for band, (a, b) in {**m.bands, **m.leads}.items():
                    vals.append([date, flight, band, len(i), *z[a:b].mean(0)])
            rows.append(
                tab.merge(
                    pd.DataFrame(vals, columns="date flight band n p2 q2".split()),
                    how="left",
                    validate="1:1",
                )
            )
    df = pd.concat(rows)
    assert len(df) == 34 * 56 * 18 and df.notna().all().all()
    axes = m.metrics + ["p2", "q2"]
    ix = ["seed", "date", "flight", "band"]
    df.groupby(["model", "band", "seed", "date"])[axes].mean().groupby(
        ["model", "band", "seed"]
    ).mean().to_csv("seeds.csv", float_format="%.10g")
    avg = pd.read_csv("seeds.csv").groupby(["model", "band"])[axes].mean()
    avg.to_csv("means.csv", float_format="%.10g")
    print(avg.xs("120-200", level=1)[["p", "q", "p2", "q2", "speed", "rate"]])
    w, direct, h, f = [
        df[df.model == n].set_index(ix)[axes].sort_index() for n in ("W", "WD", "WH", "F")
    ]
    v = dict(G0=w - h, GD=direct - f, D0=w - direct, DH=h - f, WH_minus_WD=h - direct)
    v["I"] = v["GD"] - v["G0"]
    err = (v["I"] - (v["DH"] - v["D0"])).abs().values.max()
    assert err < 1e-14
    print("identity", err)
    out = contrast(pd.concat(v, names=["term"]), ["term", "band"], "effects")
    print(out.xs("120-200", level="band").loc[["p", "q", "p2", "q2"]])


if __name__ == "__main__":
    main()
