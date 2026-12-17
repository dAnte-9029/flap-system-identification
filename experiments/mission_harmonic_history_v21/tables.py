from mission21 import *
from network import weight, checkpoint

mapping = {
    "M2": "no secondary path",
    "M3": "train mean, static",
    "M4": "origin, static",
    "M5": "origin, forward",
    "M6": "origin, reverse",
    "M7": "pair averages",
    "M8": "half speed",
    "M9": "double speed",
    "M10": "P2 phase increment",
    "M11": "learned speed",
    "M12H": "two orders",
    "M12L": "24 nodes",
    "Reverse": "reverse P2",
    "FixedDelta": "origin, mean advance",
    "FixedRead": "mean analysis, P2",
}


def main():
    cost = pd.read_csv("verification_cost.csv")
    members = pd.read_csv("members.csv")
    keys = ["model", "seed", "fold"]
    assert cost.set_index(keys).index.is_unique
    assert len(cost) == len(members) == len(cost.merge(members, on=keys))
    assert members.steps.eq(8000).all()
    rows = []
    for name, g in cost[cost.fold.isna()].groupby("model"):
        if name in ("B0", "B1"):
            arch = "V20 Full" if name == "B0" else "Wide A+C"
            mode = "original"
            gate = "200-300 eval" if name == "B0" else "none"
            loss = "L2"
            strategy = "original"
        else:
            arm, strategy = name.split("_")
            arch = "Wide A+C / eight-axis direct"
            reg = arm.startswith(("M13", "M14"))
            mode = mapping[(arm[3:] or "M5") if reg else arm]
            gate = "200-500" if arm.startswith("M14") else "120-320"
            loss = "L2+gate variance" if reg else "L2"
        rows.append(
            [
                name,
                arch,
                mode,
                gate,
                strategy,
                loss,
                int(g.parameters.iloc[0]),
                g.training_s.mean(),
                g.pretrain_s.mean(),
                g.cpu_median_ms.mean(),
                g.cpu_p95_ms.mean(),
            ]
        )
    pd.DataFrame(
        rows,
        columns="model base feature gate_ms strategy objective parameters fit_s pretrain_s latency_ms p95_ms".split(),
    ).to_csv("architecture.csv", index=False)
    d = Data("train")
    rows = []
    for f in range(3):
        idx = d.r.fold != f
        ck = checkpoint(weight("B1", 17, f))
        assert not set(d.r.date[idx]) & set(d.r.date[~idx])
        for name in cost[cost.fold == f].model.unique():
            for seed in SEEDS:
                m = checkpoint(weight(name, seed, f))
                assert m["clock"] == ck["clock"] and m["stats"] == ck["stats"]
                if name.startswith("M"):
                    assert m["f0"] == d.phase[idx, 1].mean(dtype=float)
        rows.append(
            [
                f,
                " ".join(sorted(d.r.date[~idx].unique())),
                idx.sum(),
                (~idx).sum(),
                d.phase[idx, 1].mean(dtype=float),
                *ck["clock"].values(),
            ]
        )
    pd.DataFrame(rows, columns=["fold", "held_dates", "fit_n", "eval_n", "f0", *ck["clock"]]).to_csv(
        "folds.csv", index=False
    )
    s = pd.read_csv("summary.csv")
    s[s.band.isin(map(str, range(120, 341, 20)))].to_csv("transition.csv", index=False)
    print(cost.groupby("model").size(), cost[["replay_max", "prefix_max", "tail_max"]].max())


if __name__ == "__main__":
    main()
