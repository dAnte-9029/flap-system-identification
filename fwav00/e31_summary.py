"""Prespecified E31 comparisons. All policies share target, seed and date weights."""
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from e31_eval import LOCAL, OUT, E30, REF, DAYS, SEEDS, EPS, PAIR, NAMES, read, close


def plot(summary, day):
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(11, 4.5), layout="constrained", width_ratios=[1, 1.45]
    )
    sub = summary.iloc[PAIR]
    blue, red = "#126981", "#cc622f"
    a.bar(["pi11 (B)", "M11", "D11"], sub.missed, color=blue, label="Missed correction")
    a.bar(range(3), sub.wrong, bottom=sub.missed, color=red, label="Wrong switch")
    for x, (miss, wrong) in enumerate(zip(sub.missed, sub.wrong)):
        for y, v in [(miss / 2, miss), (miss + wrong / 2, wrong)]:
            a.text(x, y, f"{v:.4f}", color="white", ha="center", va="center")
        a.text(x, miss + wrong + 0.005, f"{miss+wrong:.4f}", ha="center")
    a.set_ylim(0, sub["tail"].max() * 1.36)
    a.set_ylabel("Mean tail loss (°)")
    a.legend(frameon=False, fontsize=9)
    x = np.arange(7)
    b.bar(x - 0.19, day.G, 0.38, color="#17795c", label="pi11 − D11 (G)")
    b.bar(x + 0.19, day.D01_D11, 0.38, color="#7965a7", label="D01 − D11")
    b.set_xticks(x, DAYS)
    b.set_xlabel("September day")
    b.set_ylabel("Daily K difference (°)   ·   positive favors D11")
    b.axhline(0, color="0.3", lw=0.8)
    b.legend(frameon=False, ncol=2, fontsize=9, loc="upper center")
    b.margins(y=0.25)
    for ax in (a, b):
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "losses.png", dpi=180)


def main():
    days = read(E30 / "support.npz")["day"]
    c = read(LOCAL / "choices.npz")
    score = read(LOCAL / "scores.npz")
    a = c["actions"]
    K = score["K"]

    def breakdown(v):
        return np.stack([v[..., days == d, :].mean((-2, -1)) for d in DAYS], -1)

    def avg(v):
        return breakdown(v).mean((-1, -2))

    kd = breakdown(K).mean(1)
    k = kd.mean(1)
    summary = pd.DataFrame(
        dict(
            policy=NAMES,
            K=k,
            J=avg(score["J"]),
            worst_K=kd.max(1),
            worst_day=np.array(DAYS)[kd.argmax(1)],
            middle=avg(score["middle"]),
            tail=avg(score["tail"]),
        )
    )
    prior = pd.read_csv(REF / "summary.csv")
    close(summary.K[:5], prior.K[:5])
    close(summary.J[:5], prior.J[:5])
    day = pd.DataFrame(dict(day=DAYS, starts=[sum(days == d) for d in DAYS]))
    seed = pd.DataFrame(dict(seed=SEEDS))

    def add(label, v):
        ds = breakdown(v)
        day[label] = ds.mean(0)
        seed[label] = ds.mean(1)

    for name, v in zip(NAMES, K):
        add("K_" + name, v)
    for key in ["missed", "wrong", "changed", "mse"]:
        values = avg(score[key])
        summary.loc[PAIR, "gap_rmse" if key == "mse" else key] = (
            np.sqrt(values) if key == "mse" else values
        )
        for r, v in zip(PAIR, score[key]):
            add(key + "_" + NAMES[r], v)
    for key, values in zip(
        ["effective_rows", "max_date_weight"], c["stats"].transpose(1, 0, 2, 3, 4)
    ):
        summary.loc[[5, 6, 7], key] = avg(values)[[0, 0, 1]]
        add(key + "_11", values[0])
        add(key + "_01", values[1])
    summary.to_csv(OUT / "summary.csv", index=False, na_rep="NA")
    comparisons = {}
    for label, left, right in [
        ("G", 3, 6),
        ("G_shape", 5, 6),
        ("B_M11", 3, 5),
        ("E_D11", 1, 6),
        ("L_D11", 2, 6),
        ("D01_D11", 7, 6),
    ]:
        add(label, K[left] - K[right])
        g = day[label].values
        best = np.flatnonzero(g >= g.max() - EPS)[0]
        rest = np.delete(g, best).mean()
        nd, ns = int(sum(g > EPS)), int(sum(seed[label] > EPS))
        comparisons[label] = dict(
            mean=g.mean(),
            days=nd,
            seeds=ns,
            best_day=DAYS[best],
            without_best=rest,
            without11=g[np.array(DAYS) != 11].mean(),
            support=bool(nd >= 5 and ns >= 2 and rest > EPS),
        )
    pieces = dict(
        missed_saved=score["missed"][0] - score["missed"][2],
        wrong_saved=score["wrong"][0] - score["wrong"][2],
        shape_disagree=a[5] != a[6],
        middle_disagree=a[7] % 4 != a[6] % 4,
        middle_gain=score["middle"][7] - score["middle"][6],
        tail_gain=score["tail"][7] - score["tail"][6],
    )
    close(pieces["missed_saved"] + pieces["wrong_saved"], K[3] - K[6])
    close(pieces["middle_gain"] + pieces["tail_gain"], K[7] - K[6])
    for label, v in pieces.items():
        add(label, v)
    day.to_csv(OUT / "daily.csv", index=False)
    seed.to_csv(OUT / "seeds.csv", index=False)
    passed = bool(k[3] - k[6] >= 0.05 and comparisons["G"]["support"])
    shape = bool(k[5] - k[6] > EPS and comparisons["G_shape"]["support"])
    best = min(k[1], k[2], k[7])
    promote = bool(
        passed
        and min(k[0], k[4]) - k[6] > EPS
        and best > 0
        and best - k[6] >= max(0.1, 0.1 * best)
        and all(comparisons[name]["support"] for name in ["E_D11", "L_D11", "D01_D11"])
    )
    result = dict(
        comparisons=comparisons,
        main_passed=passed,
        shape_supported=shape,
        delta_same=min(k[1], k[7]) - k[6],
        best_single=best,
        gain_vs_best=best - k[6],
        relative_vs_best=(best - k[6]) / best if best else None,
        promote=promote,
        route="longer_multistage" if promote else "middle_with_late_choice",
        retain="D11" if passed else "pi11",
        **{key: avg(v) for key, v in pieces.items()},
    )
    cfg = dict(
        plan="a265d26",
        baseline="175a3a0",
        dataset="trajectory_v3_september_expanded/train",
        support="E30 S8",
        days=DAYS,
        seeds=SEEDS,
        mode=3,
        targets=[0, 30, 0.25],
        cells_per_policy=a[0].size,
        late_index=4,
        branch=6,
        end=9,
        roll=0.25,
        calibration_rows=[221, 242, 177, 217, 194, 209, 222],
        mass=0.25,
        bandwidth_floor=1e-6,
        sd_floor=EPS,
        tolerance=EPS,
        primary=0.05,
        absolute=0.1,
        relative=0.1,
        required_days=5,
        required_seeds=2,
    )
    for name, data in [("decision", result), ("config", cfg)]:
        (OUT / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")
    plot(summary, day)


if __name__ == "__main__":
    main()
