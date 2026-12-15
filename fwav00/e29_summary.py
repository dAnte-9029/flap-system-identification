"""Day-equal E29 decision and figure from local locked scores."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from e29_run import read, LOCAL, OLD, OUT, REF, METHODS, DAYS, SEEDS, EPS, daily


def plot(day, parts):
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(10, 4), width_ratios=[1.7, 1], layout="constrained"
    )
    blue, red = "#00766e", "#ba472d"
    vals = np.r_[day, day.mean()]
    a.bar(range(8), vals, color=[blue if x > 0 else red for x in vals])
    a.set_xticks(range(8), [*DAYS, "Mean"])
    a.set_xlabel("September day")
    a.set_ylabel("K(I) − K(Hist)  (°)")
    a.set_title("Daily gain")
    a.axvline(6.5, color="0.6", ls=":")
    b.bar(["Correct", "Wrong", "Net"], parts, color=[blue, red, "#263954"])
    b.set_title("Contribution to mean gain (°)")
    for ax, v in [(a, vals), (b, parts)]:
        ax.axhline(0, color="0.3", lw=0.8)
        ax.margins(y=0.20)
        ax.spines[["top", "right"]].set_visible(False)
        for i, x in enumerate(v):
            ax.annotate(
                f"{x:+.3f}",
                (i, x),
                xytext=(0, 5 if x >= 0 else -13),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
    fig.savefig(OUT / "gains.png", dpi=180)


def main():
    p = read(OLD / "prefix.npz")
    s = read(LOCAL / "scores.npz")
    a = read(LOCAL / "choices.npz")["actions"]
    days = p["day"]

    def byday(v):
        return daily(v, days).mean(-2)

    K, J = s["K"], s["J"]
    k, j, tail, mse = map(byday, [K, J, J > 1, s["mse"]])
    fm = np.stack([s["fm"][:, days == d].mean(1) for d in DAYS], 1)
    summary = pd.DataFrame(
        dict(
            method=METHODS,
            K=k.mean(1),
            J=j.mean(1),
            above=tail.mean(1),
            worst=j.max(1),
            worst_day=np.array(DAYS)[j.argmax(1)],
            pair_rmse=np.sqrt(mse.mean(1)),
            fact_rmse=np.sqrt(fm.mean(1)),
        )
    ).set_index("method")
    ref = pd.read_csv(REF / "summary.csv").set_index("method")
    np.testing.assert_allclose(
        summary.loc[["U", "C"]], ref.loc[["U", "C"]], atol=EPS, rtol=0
    )
    summary.to_csv(OUT / "summary.csv")
    table = pd.DataFrame(dict(day=DAYS, starts=[sum(days == d) for d in DAYS]))
    seeds = pd.DataFrame(dict(seed=SEEDS))
    for name, v in zip(["K", "J", "pair_mse", "fact_mse"], [k, j, mse, fm]):
        for label, col in zip(METHODS, v):
            table[name + "_" + label] = col
    for label, l, r in [
        ("delta", 2, 3),
        ("U_Hist", 0, 3),
        ("C_D", 1, 4),
        ("U_I", 0, 2),
    ]:
        ds = daily(K[l] - K[r], days)
        table[label] = ds.mean(0)
        seeds[label] = ds.mean(1)
    seeds.to_csv(OUT / "seeds.csv", index=False)
    diff = K[2] - K[3]
    day = table.delta.to_numpy()
    gain = day.mean()
    for name, mask in [
        ("correct", diff > EPS),
        ("wrong", diff < -EPS),
        ("tie", abs(diff) <= EPS),
    ]:
        mask &= a[2] != a[3]
        table[name + "_gain"] = byday(diff * mask)
        table[name + "_weight"] = byday(mask)
    table["center"] = byday(K[2] - s["km"])
    table["contrast"] = byday(s["km"] - K[3])
    table.to_csv(OUT / "daily.csv", index=False)
    best = np.flatnonzero(day >= day.max() - EPS)[0]
    rest = np.delete(day, best).mean()
    ki = summary.at["I", "K"]
    win = int(sum(day > EPS))
    seed = int(sum(seeds.delta > EPS))
    main_pass = bool(
        ki > 0
        and gain >= 0.1
        and gain >= 0.1 * ki
        and win >= 5
        and seed >= 2
        and rest > EPS
        and table.U_Hist.mean() >= 0.1
        and summary.at["Hist", "K"] <= summary.at["C", "K"]
    )
    direct = bool(table.C_D.mean() >= 0.1 and sum(table.C_D > EPS) >= 5)
    pred = {}
    for label, l, r in [("Hist", 2, 3), ("D", 1, 4)]:
        counts = [int(sum(v[l] - v[r] > EPS)) for v in [mse, fm]]
        stable = min(counts) >= 5 and all(
            np.sqrt(v[l].mean()) - np.sqrt(v[r].mean()) > EPS for v in [mse, fm]
        )
        pred[label] = dict(
            pair_days=counts[0], fact_days=counts[1], stable=bool(stable)
        )
    if main_pass:
        route = "multistage_Hist"
    elif direct and pred["D"]["stable"]:
        route = "multistage_D"
    elif any(v["stable"] for v in pred.values()):
        route = "cost_difference"
    else:
        route = "later_feedback_U"
    result = dict(
        delta=gain,
        relative=gain / ki if ki else None,
        days=win,
        seeds=seed,
        best=DAYS[best],
        without_best=rest,
        without11=day[np.array(DAYS) != 11].mean(),
        prediction=pred,
        passed=main_pass,
        D_decision=direct,
        route=route,
        fallback_weight=byday(s["bad"]).mean(),
        fact_failures=int(s["ff"].sum()),
        outside_pair_weight_I_Hist=byday(s["out"].mean(-1)).mean(1).tolist(),
        outside_F_counts_I_Hist=s["of"].sum(0).tolist(),
        **table.loc[:, "U_Hist":].mean().to_dict(),
    )
    (OUT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(day, [result["correct_gain"], result["wrong_gain"], gain])


if __name__ == "__main__":
    main()
