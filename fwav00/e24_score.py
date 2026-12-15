"""Equal losses within event, then equal events within day and equal days."""
from e24_train import DAYS, SEEDS, ROOT, DEST
from e22_cross import stability
import numpy as np
import pandas as pd
import json

METRICS = ["roll", "yaw", "tas", "roll2", "yaw2", "tas2"]
GROUPS = ["mid", "main", "hold", "deviate"]
EPS = 1e-9


def save(name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(DEST / (name + ".csv"), index=False, na_rep="不可估")
    return df


def errors(x, paths):
    truth = np.load(ROOT / "truth.npy")
    f = paths[paths.hits.isna()].copy()
    diff = np.stack(f.path) - truth[x.index.get_indexer(f.origin)]
    sq = (diff[:, :, [0, 4, 2]] * [180 / np.pi, 180 / np.pi, 1]) ** 2
    f[METRICS] = np.column_stack([sq.mean(1), sq[:, -1]])
    f.to_pickle(ROOT / "loss.pkl")
    # Expand each frozen reference against each paired seed.
    refs = f[f.seed == 0]
    f = pd.concat([f[f.seed != 0]] + [refs.assign(seed=s) for s in SEEDS])
    return (
        f.set_index(["origin", "seed", "kind"])[METRICS]
        .unstack(["seed", "kind"])
        .loc[x.index]
    )


def facts(x, l):
    daily, summary, paired, byseed, checks = [], [], [], [], []
    for group in GROUPS:
        for mode in [0, 3, 15]:
            sub = x[x[group] & ((mode == 0) | (x["mode"] == mode))]
            base = dict(group=group, mode=mode)
            frame = l.loc[sub.index]
            days = frame.groupby(sub.day).mean()
            keys = ["GF", "NF", "PF", "DF", "O"]
            if group == "mid" and not mode:
                keys += ["GC", "NC", "PC", "DC"]
            if group == "deviate" and not mode:
                keys += ["XF"]
            n = sub.day.value_counts()
            means = {}
            for key in keys:
                v = (
                    days.xs(key, axis=1, level="kind")
                    .T.groupby(level=0)
                    .mean()
                    .T[METRICS]
                )
                means[key] = v
                for d in DAYS:
                    daily.append(
                        dict(
                            **base,
                            kind=key,
                            day=d,
                            n=n.get(d, 0),
                            **v.reindex(DAYS).loc[d].to_dict(),
                        )
                    )
                summary.append(
                    dict(
                        **base,
                        kind=key,
                        n=len(sub),
                        days=len(days),
                        **np.sqrt(v.mean()).to_dict(),
                    )
                )
            pairs = ["PF-DF", "NF-PF", "NF-DF"]
            if "XF" in keys:
                pairs += ["XF-DF"]
            for pair in pairs:
                left, right = pair.split("-")
                gain = means[left].yaw2 - means[right].yaw2
                sm = (
                    stability(gain)
                    if len(days) == 7
                    else dict(mean=gain.mean(), direction=0)
                )
                wins = []
                for s in SEEDS:
                    a, b = [days["yaw2", s, k].mean() for k in [left, right]]
                    wins.append(a - b)
                    byseed.append(
                        dict(
                            **base,
                            pair=pair,
                            seed=s,
                            gain=a - b,
                            reduction=1 - np.sqrt(b / a),
                        )
                    )
                direction = sm.pop("direction")
                if sum(direction * g > EPS for g in wins) < 2:
                    direction = 0
                paired.append(
                    dict(
                        **base,
                        pair=pair,
                        days=len(days),
                        n=len(sub),
                        **sm,
                        stable=direction,
                        reduction=1
                        - np.sqrt(means[right].yaw2.mean() / means[left].yaw2.mean()),
                        without11=gain.drop(11, errors="ignore").mean(),
                        **{f"d{d}": gain.get(d, np.nan) for d in DAYS},
                    )
                )
            if group == "mid" and not mode:
                for m in "GNPD":
                    f, c, o = [means[k] for k in [m + "F", m + "C", "O"]]
                    diff = c - f
                    stat = stability(diff.roll + diff.yaw)
                    tests = {
                        k: f[k].mean() < o[k].mean() - EPS
                        for k in ["roll", "yaw", "yaw2"]
                    }
                    tests.update(
                        tas=np.sqrt(f.tas.mean()) <= 1.25 * np.sqrt(o.tas.mean()) + EPS,
                        valid=len(f) == 7 and np.isfinite([f, c]).all(),
                        cf=stat["direction"] == 1,
                    )
                    checks.append(
                        dict(
                            model=m,
                            **tests,
                            passed=all(tests.values()),
                            **stat,
                            **{
                                f"gain_{k}_{d}": diff.loc[d, k]
                                for d in DAYS
                                for k in ["roll", "yaw"]
                            },
                        )
                    )
    save("daily_mse", daily)
    save("seeds", byseed)
    return save("rmse", summary), save("pairs", paired), save("qualification", checks)


def responses(x, paths):
    rows = []
    hits = []
    part = paths[paths.hits.notna()]
    for key, g in part.groupby(["kind", "seed"]):
        h = np.stack(g.hits)
        for j in range(10):
            hits.append(
                dict(
                    kind=key[0],
                    seed=key[1],
                    j=j,
                    n=len(g),
                    missing=(~h[:, j]).sum(),
                    fraction=(~h[:, j]).mean(),
                    lost_to_date=(~h[:, : j + 1].all(1)).mean(),
                )
            )
    save("support", hits)
    for m in "GNPD":
        for pair in ["BA", "HB"]:
            for seed in SEEDS if m in "PD" else [0]:
                g = part[part.seed == seed]
                sub = x[x.S]
                a, b = [
                    np.stack(
                        g[g.kind == m + k].set_index("origin").loc[sub.index, "path"]
                    )
                    for k in pair
                ]
                diff = np.rad2deg(a - b) * sub.sign.values[:, None, None]
                for d in DAYS + [0]:
                    z = diff[sub.day == d] if d else diff
                    avg = (
                        lambda v: v.mean(0)
                        if d
                        else np.mean([v[sub.day == day].mean(0) for day in DAYS], 0)
                    )
                    for j, (r, _, _, _, y) in enumerate(avg(z)):
                        rows.append(
                            dict(
                                model=m,
                                pair=pair,
                                seed=seed,
                                day=d,
                                n=len(z),
                                step=j + 1,
                                roll=r,
                                yaw=y,
                                negative=avg(z[:, j, 4] < 0),
                            )
                        )
    save("response", rows)


def decide(rmse, pairs, qual):
    v = rmse[rmse["mode"] == 0].set_index(["group", "kind"])
    p = pairs[pairs["mode"] == 0].set_index(["group", "pair"])
    j = int(p.loc[("main", "PF-DF"), "stable"])
    ratios = {}
    nominees = []
    for m in "PD":
        ratio = [
            v.loc[(g, m + "F"), k] / v.loc[(g, "NF"), k]
            for g, k in [("mid", "roll"), ("hold", "yaw2"), ("deviate", "yaw2")]
        ]
        ratios[m] = ratio
        gain = p.loc["mid", "NF-" + m + "F"]
        if (
            qual.set_index("model").loc[m, "passed"]
            and gain.stable == 1
            and gain.reduction >= 0.02
            and p.loc[("main", "NF-" + m + "F"), "mean"] > EPS
            and max(ratio) <= 1.05
        ):
            nominees.append(m)
    keep = (
        "N" if not nominees else ("D" if len(nominees) == 2 and j == 1 else nominees[0])
    )
    result = dict(
        J_direction=j,
        ratios=ratios,
        nominees=nominees,
        keep=keep,
        next="paired"
        if nominees
        else "tracking"
        if ratios["P"][0] > 1.05
        else "identification",
    )
    (DEST / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    x = pd.read_pickle(ROOT / "events.pkl")
    paths = pd.concat([pd.read_pickle(ROOT / f"paths{d}.pkl") for d in DAYS])
    save(
        "status",
        paths.groupby(["day", "kind", "seed"])
        .agg(
            n=("origin", "size"),
            fail=("fail", "sum"),
            outside=("outside", "sum"),
            outside_fraction=("outside", "mean"),
        )
        .reset_index(),
    )
    if paths.fail.any():
        raise FloatingPointError("See status.csv. Complete comparisons blocked.")
    tables = facts(x, errors(x, paths))
    responses(x, paths)
    decide(*tables)
