"""Equal-day metrics, prescribed comparisons and routing from locked records."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from e30_eval import LOCAL, OUT, NAMES, EPS, read
from e27_evaluate import SEEDS


def plot(table, daily):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    colors = ["#788695", "#187198", "#d8871c", "#007962", "#8b698d"]
    bars = a.barh(NAMES, table.K[:5], color=colors)
    a.invert_yaxis()
    a.bar_label(bars, fmt="%.4f", padding=4)
    a.set_xlim(0, table.K.max() * 1.25)
    a.set_xlabel("Mean K (°)   ·   lower is better")
    x = np.arange(len(daily))
    b.bar(x - 0.19, daily.E_B, 0.38, color=colors[1], label="pi10 − pi11")
    b.bar(x + 0.19, daily.L_B, 0.38, color=colors[2], label="pi01 − pi11")
    b.set_xticks(x, daily.day)
    b.axhline(0, color="0.3", lw=0.8)
    b.set_xlabel("September day")
    b.set_ylabel("Gain from second update (°)")
    b.legend(frameon=False, fontsize=9, ncol=2)
    b.margins(y=0.25)
    for ax in [a, b]:
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "feedback.png", dpi=180)


def main():
    sup = read(LOCAL / "support.npz")
    score = read(LOCAL / "scores.npz")
    act = read(LOCAL / "actions.npz")["actions"]
    days = sup["day"][sup["keep"]]
    dates = np.unique(days)

    def daily(v):
        return np.stack([v[..., days == d, :].mean((-2, -1)) for d in dates], -1)

    def avg(v):
        return daily(v).mean((-1, -2))

    cover = pd.read_csv(OUT / "coverage.csv")
    enough = (
        len(days) >= 100
        and len(np.unique(sup["fid"][sup["keep"]])) >= 20
        and sum((cover.starts >= 3) & (cover.flights >= 2)) >= 5
    )
    K = score["K"]
    k = avg(K)
    kd = daily(K).mean(1)
    o, e, l, b, et = act
    zero = np.zeros_like(o, bool)
    early = np.stack([zero, e != o, zero, e != o, et != o])
    late = np.stack([zero, zero, l != o, b != e, zero])
    summary = pd.DataFrame(
        dict(
            policy=NAMES + ["old_U"],
            K=k,
            J=avg(score["J"]),
            paid=avg(score["paid"]),
            worst_K=kd.max(1),
            worst_day=dates[kd.argmax(1)],
            above=avg(K > 1),
            early_change=np.r_[avg(early), np.nan],
            late_change=np.r_[avg(late), np.nan],
        )
    )
    summary.to_csv(OUT / "summary.csv", index=False, na_rep="NA")
    day = pd.DataFrame(dict(day=dates, starts=[sum(days == d) for d in dates]))
    seeds = pd.DataFrame(dict(seed=SEEDS))
    for name, v in zip(summary.policy, K):
        day[name] = daily(v).mean(0)
        seeds[name] = daily(v).mean(1)
    comparisons = {}
    for label, left, right in [
        ("E_B", 1, 3),
        ("L_B", 2, 3),
        ("E_L", 1, 2),
        ("tail_L", 4, 2),
        ("O_E", 0, 1),
        ("O_L", 0, 2),
        ("oldU_E", 5, 1),
    ]:
        ds = daily(K[left] - K[right])
        g = ds.mean(0)
        day[label] = g
        seeds[label] = ds.mean(1)
        best = np.flatnonzero(g >= g.max() - EPS)[0]
        rest = np.delete(g, best).mean()
        nw = int(sum(g > EPS))
        ns = int(sum(ds.mean(1) > EPS))
        comparisons[label] = dict(
            mean=g.mean(),
            days=nw,
            seeds=ns,
            best_day=int(dates[best]),
            without_best=rest,
            without11=g[dates != 11].mean(),
            supported=bool(nw * 3 >= 2 * len(dates) and ns >= 2 and rest > EPS),
        )
    diff = K[1] - K[3]
    extra = dict(
        V=score["V"],
        middle=score["middle"],
        yaw=score["yaw"],
        roll=score["roll"],
        correct_gain=np.where(diff > EPS, diff, 0),
        wrong_gain=np.where(diff < -EPS, diff, 0),
        correct_weight=(b != e) & (diff > EPS),
        wrong_weight=(b != e) & (diff < -EPS),
        tie_weight=(b != e) & (abs(diff) <= EPS),
    )
    for key, v in extra.items():
        day[key] = daily(v).mean(0)
    fact = np.array([score["fact"][days == d].mean(0) for d in dates])
    day["early_F_mse"], day["late_F_mse"] = fact.T
    day.to_csv(OUT / "daily.csv", index=False)
    seeds.to_csv(OUT / "seeds.csv", index=False)
    ref = min(k[1], k[2])
    delta = ref - k[3]
    limit = avg(score["V"]) - max(0, k[1] - k[2])
    threshold = max(0.1, 0.1 * ref)
    passed = bool(
        enough
        and ref > 0
        and delta >= threshold
        and comparisons["E_B"]["supported"]
        and comparisons["L_B"]["supported"]
        and k[0] - k[3] > EPS
    )
    better = bool(k[4] - k[3] > EPS)
    if not enough:
        route = "support"
    elif passed and better:
        route = "longer_multistage"
    elif k[0] - k[2] > EPS and all(
        comparisons[c]["mean"] >= 0.1 and comparisons[c]["supported"]
        for c in ("E_L", "tail_L")
    ):
        route = "single_late"
    elif limit < threshold:
        route = (
            "tail_duration_or_task" if avg(score["V"]) < threshold else "middle_choice"
        )
    else:
        route = "late_cost_difference"
    result = dict(
        cells=int(o.size),
        coverage_ok=bool(enough),
        comparisons=comparisons,
        delta=delta,
        relative=delta / ref if ref else None,
        delta_max=limit,
        gap=limit - delta,
        threshold=threshold,
        passed=passed,
        beats_early_tail=better,
        route=route,
        fact_rmse=np.sqrt(fact.mean(0)).tolist(),
        **{name: avg(v) for name, v in extra.items()},
    )
    (OUT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    config = dict(
        plan="8ee6863",
        baseline="cb4c6f2",
        dataset="trajectory_v3_september_expanded/train",
        days=dates.tolist(),
        seeds=SEEDS,
        mode=3,
        targets=[0, 30, 0.25],
        prefix="E28 E0",
        leaves=["A", "L", "B", "H", "A'", "L'", "B'", "H'"],
        windows=[1, 4],
        branch=[3, 6],
        terminal=9,
        dt=0.2,
        roll=0.25,
        eps=EPS,
        minimum=0.1,
        relative=0.1,
        calibration_rows=1482,
    )
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    plot(summary, day)


if __name__ == "__main__":
    main()
