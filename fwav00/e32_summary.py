"""E32 paired date-level contrasts, bounds and prescribed decision."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from e32_eval import LOCAL, OUT, REF, E30, NAMES, DAYS, SEEDS, EPS, COUNTS, read, close

SINGLES = ["pi10", "pi01", "early_tail", "D01", "C0", "R0", "W"]


def plot(summary, daily):
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(11, 4.5), layout="constrained", width_ratios=[1, 1.6]
    )
    blue, green = "#326591", "#007b69"
    row = summary.loc[["C0", "C1", "R0", "R1"]]
    bars = a.barh(row.index, row.K, color=["#91b1ca", blue, "#87c6b3", green])
    a.bar_label(bars, fmt="%.5f", padding=4)
    a.set_xlim(0, 1.32 * row.K.max())
    a.invert_yaxis()
    a.set_xlabel("Mean K (°)   ·   lower is better")
    x = np.arange(len(DAYS))
    b.bar(x - 0.19, daily.G, 0.38, color=green, label="G   ·   C1 − R1")
    b.bar(x + 0.19, daily.G0, 0.38, color=blue, label="G0   ·   C0 − R0")
    b.axhline(0, color=".3", lw=0.8)
    b.set_xticks(x, DAYS)
    b.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1))
    b.set_xlabel("September day")
    b.set_ylabel("Daily gain from lookahead (°)")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "planning.png", dpi=180)


def main():
    days = read(E30 / "support.npz")["day"]
    scores = read(LOCAL / "scores.npz")
    K, J = scores["K"], scores["J"]

    def parts(v):
        return np.stack([v[..., days == d, :].mean((-1, -2)) for d in DAYS], -1)

    def avg(v):
        return parts(v).mean((-2, -1))

    kd = parts(K).mean(1)
    k = avg(K)
    summary = pd.DataFrame(
        dict(
            policy=NAMES,
            K=k,
            J=avg(J),
            worst_K=kd.max(1),
            worst_day=np.array(DAYS)[kd.argmax(1)],
            above_1=avg(K > 1),
        )
    ).set_index("policy")
    prior = pd.read_csv(REF / "summary.csv").set_index("policy")
    close(summary.loc[prior.index, ["K", "J"]], prior[["K", "J"]])
    close(summary.at["pi11", "K"], 0.9659452017)
    summary.to_csv(OUT / "summary.csv")
    day = pd.DataFrame(dict(day=DAYS, starts=[sum(days == d) for d in DAYS]))
    seed = pd.DataFrame(dict(seed=SEEDS))

    def add(label, v):
        ds = parts(v)
        day[label] = ds.mean(0)
        seed[label] = ds.mean(1)

    for name, v in zip(NAMES, K):
        add("K_" + name, v)
    g, g0 = K[1] - K[3], K[0] - K[2]
    close(g - g0, (K[2] - K[3]) - (K[0] - K[1]))
    pairs = {
        "G": g,
        "G0": g0,
        "I": g - g0,
        "B_C1": K[8] - K[1],
        "B_R1": K[8] - K[3],
        "D11_R1": K[11] - K[3],
        "C_late": K[0] - K[1],
        "R_late": K[2] - K[3],
    }
    pairs.update({name + "_R1": K[NAMES.index(name)] - K[3] for name in SINGLES})
    close(pairs["B_R1"], pairs["B_C1"] + g)
    stats = {}
    for label, v in pairs.items():
        add(label, v)
        d = day[label].values
        best = np.flatnonzero(d >= max(d) - EPS)[0]
        rest = np.delete(d, best).mean()
        nd = int(sum(d > EPS))
        ns = int(sum(seed[label] > EPS))
        stats[label] = dict(
            mean=d.mean(),
            days=nd,
            seeds=ns,
            best=DAYS[best],
            without_best=rest,
            without11=d[np.array(DAYS) != 11].mean(),
            supported=bool(nd >= 5 and ns >= 2 and rest > EPS),
        )
    s = scores["switch"]
    h = scores["g1"].clip(min=0)
    rev = (scores["g0"] <= 0) * h
    pieces = dict(
        switch=s,
        predicted=scores["predicted"],
        positive=s * h,
        negative=s * scores["g1"].clip(max=0),
        H=h,
        H_rev=rev,
        captured_rev=s * rev,
    )
    close(g, pieces["positive"] + pieces["negative"])
    for label, v in pieces.items():
        add(label, v)
    day.to_csv(OUT / "daily.csv", index=False)
    seed.to_csv(OUT / "seeds.csv", index=False)
    S = summary.loc[SINGLES, "K"].min()
    tied = [name for name in SINGLES if summary.at[name, "K"] <= S + EPS]
    passed = bool(avg(g) >= 0.05 and stats["G"]["supported"])
    interaction = passed and stats["I"]["supported"]
    promote = bool(
        interaction
        and S > 0
        and S - k[3] >= max(0.1, 0.1 * S)
        and all(
            stats[key]["supported"]
            for key in ["B_R1", "W_R1"] + [n + "_R1" for n in tied]
        )
    )
    route = (
        "longer_multistage"
        if promote
        else ("midflight_target" if avg(rev) < 0.05 else "independent_generator")
    )
    result = dict(
        comparisons=stats,
        main_passed=passed,
        extra_late_benefit_supported=interaction,
        S=S,
        strongest=tied,
        gain_vs_S=S - k[3],
        relative=(S - k[3]) / S if S else None,
        promote=promote,
        route=route,
        **{label: avg(v) for label, v in pieces.items()},
    )
    cfg = dict(
        plan="b20c29c",
        baseline="bf15dc2",
        dataset="trajectory_v3_september_expanded/train",
        support="E30 S8",
        mode=3,
        days=DAYS,
        seeds=SEEDS,
        targets=[0, 30, 0.25],
        cells_per_policy=g.size,
        observations=[1, 4],
        branches=[3, 6],
        terminal=9,
        dt=0.2,
        roll=0.25,
        late="E30 U",
        calibration_rows=COUNTS,
        eps=EPS,
        minimum=0.05,
        days_required=5,
        seeds_required=2,
        singles=SINGLES,
        absolute=0.1,
        relative=0.1,
        reversal_min=0.05,
    )
    for name, data in [("decision", result), ("config", cfg)]:
        (OUT / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")
    plot(summary, day)


if __name__ == "__main__":
    main()
