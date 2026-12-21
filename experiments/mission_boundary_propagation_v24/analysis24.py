from core24 import *
import analysis23 as base
from factorial import contrast


def paired(df, keys, cols, label):
    v = {
        n: g.set_index(["date", "flight", "seed", *keys])[cols].astype(float).sort_index()
        for n, g in df.groupby("model")
    }
    assert set(v) == set(models)
    assert all(x.index.equals(v["WD"].index) and x.index.is_unique for x in v.values())
    terms = dict(
        static24=v["WD"] - v["S24"],
        static4=v["WD4"] - v["S4"],
        advance24=v["S24"] - v["F"],
        advance4=v["S4"] - v["F4"],
    )
    terms["J_static"] = terms["static4"] - terms["static24"]
    terms["J_advance"] = terms["advance4"] - terms["advance24"]
    terms["J_total"] = (v["WD4"] - v["F4"]) - (v["WD"] - v["F"])
    err = (terms["J_total"] - terms["J_static"] - terms["J_advance"]).abs().values.max()
    print(label, "identity", err)
    assert err < 1e-14
    if label == "beats":
        closure = max(
            (z.total - z[a] - z[b] - z[c]).abs().max()
            for z in terms.values()
            for a, b, c in [
                ("mean2", "sync", "residual"),
                ("line2", "sync_after_line", "residual_after_line"),
            ]
        )
        print("paired closure", closure)
        assert closure < 1e-12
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
    contrast(pd.concat(terms, names=["term"]), ["term", *keys], label)
    day = pd.read_csv(label + "_date.csv.gz")
    day[cols] = (day.groupby(["term", *keys])[cols].transform("sum") - day[cols]) / 4
    day.to_csv(label + "_omit.csv.gz", index=False, float_format="%.10g")


if __name__ == "__main__":
    d = Data("dev")
    df = pd.concat(
        [pd.read_parquet(L / "old.parquet").query("model!='W'")]
        + [score(d, "S4", s) for s in SEEDS]
    )
    assert len(df) == 34 * 56 * 18 and df.groupby(["date", "flight", "band"]).n.nunique().max() == 1
    df[["date", "flight", "n"]].drop_duplicates().to_csv("support.csv", index=False)
    paired(df, ["band"], m.metrics + ["p2", "q2"], "effects")
    base.models, base.pred, base.paired = models, pred, paired
    base.cycles(d)
