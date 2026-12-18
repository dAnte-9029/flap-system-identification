from model23 import *
from factorial import contrast
from beats import observations, decompose


def paired(df, keys, cols, label):
    v = {
        n: g.set_index(["date", "flight", "seed", *keys])[cols].astype(float).sort_index()
        for n, g in df.groupby("model")
    }
    assert set(v) == set(models)
    for t in v.values():
        assert t.index.equals(v["W"].index) and t.index.is_unique and t.notna().all().all()
    terms = dict(
        L0=v["WD4"] - v["WD"], LH=v["F4"] - v["F"], G24=v["WD"] - v["F"], G4=v["WD4"] - v["F4"]
    )
    terms["J"] = terms["L0"] - terms["LH"]
    err = (terms["J"] - (terms["G4"] - terms["G24"])).abs().values.max()
    assert err < 1e-14
    print(label, "identity", err)
    if label == "effects":
        terms["F4-WH"] = v["F4"] - v["WH"]
        terms["F4-WD"] = v["F4"] - v["WD"]
        relative(v)
    else:
        closure = max(
            (z.total - z[base] - z[sync] - z[res]).abs().max()
            for z in terms.values()
            for base, sync, res in [
                ("mean2", "sync", "residual"),
                ("line2", "sync_after_line", "residual_after_line"),
            ]
        )
        print("paired closure", closure)
        assert closure < 1e-12
    out = contrast(pd.concat(terms, names=["term"]), ["term", *keys], label)
    df.groupby(["model", *keys, "seed", "date"])[cols].mean().groupby(
        ["model", *keys, "seed"]
    ).mean().to_csv(label + "_members.csv", float_format="%.10g")
    raw = pd.concat(v, names=["model"])
    raw.to_csv(label + "_groups.csv.gz", float_format="%.10g")
    avg = raw.groupby(["model", *keys, "date"]).mean().groupby(["model", *keys]).mean()
    avg.to_csv("means.csv" if label == "effects" else "energy.csv", float_format="%.10g")
    if label == "effects":
        print(avg.xs("120-200", level=1)[["p", "q", "p2", "q2", "speed", "rate"]])
        print(out.xs("120-200", level="band").loc[["p", "q", "p2", "q2"]])
        day = (
            pd.read_csv("effects_date.csv.gz")
            .query("band=='120-200' and term in ['LH','J','L0']")
            .set_index(["term", "date"])[["p", "q", "p2", "q2"]]
        )
        omit = (day.groupby("term").transform("sum") - day) / 4
        day.join(omit.add_prefix("omit_")).to_csv("dates.csv")
    else:
        print(out["mean"].unstack("metric").round(7).to_string())


def relative(v):
    def draw(n):
        f = v[n].groupby(["date", "flight", "band"]).mean().unstack("band")
        return f.columns, np.vstack(
            [f.groupby("date").mean().mean().values, boot(f.index) @ f.values]
        )

    def ratio(a, b):
        idx, num = draw(a)
        ix, den = draw(b)
        assert idx.equals(ix) and den.min() > 0
        return idx, (num - den) / den

    idx, r = ratio("WD4", "WD")
    _, h = ratio("F4", "F")
    rows = []
    for term, val in [("L0/WD", r), ("LH/F", h), ("difference", r - h)]:
        rows.append(
            pd.DataFrame(
                np.column_stack([val[0], np.percentile(val[1:], [2.5, 97.5], axis=0).T]),
                index=idx,
                columns=["mean", "lo", "hi"],
            )
        )
    pd.concat(rows, keys=["L0/WD", "LH/F", "difference"], names=["term", "metric", "band"]).to_csv(
        "relative.csv.gz", float_format="%.10g"
    )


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
        checks.append(check)
        for (day, flight), idx in d.groups.items():
            values = parts[idx].mean(0).reshape(len(models), 3, 2, -1)
            for j, n in enumerate(models):
                for si, s in enumerate(SEEDS):
                    for ai, axis in enumerate("pq"):
                        out.append([day, flight, k, n, s, axis, *values[j, si, ai]])
    pd.DataFrame(
        checks,
        columns="beat windows min_nodes max_nodes cond cond_line closure crossing_fraction off_fraction mean_ms".split(),
    ).to_csv("coverage.csv", index=False)
    paired(
        pd.DataFrame(out, columns=["date", "flight", "beat", "model", "seed", "axis", *cols]),
        ["beat", "axis"],
        cols,
        "beats",
    )


if __name__ == "__main__":
    d = Data("dev")
    df = pd.concat(
        [pd.read_parquet(L / "old23.parquet")] + [score(d, n, s) for n in templates for s in SEEDS]
    )
    assert len(df) == 34 * 56 * 18 and df.groupby(["date", "flight", "band"]).n.nunique().max() == 1
    df[["date", "flight", "n"]].drop_duplicates().to_csv("support.csv", index=False)
    paired(df, ["band"], m.metrics + ["p2", "q2"], "effects")
    cycles(d)
