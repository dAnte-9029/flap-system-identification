"""Regret with a single shared action per target."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from study import RAD

GOALS = np.arange(121) / 4


def regret(cost):
    return (cost - cost.min(1, keepdims=True)).max(0).min(0)


def score(paths, sign):
    ends = np.array([[paths[m + a][0][-1] for a in "AB"] for m in "GN"])
    y = sign * ends[:, :, 4] / RAD
    r = ends[:, :, 0] / RAD
    c = y.mean(1, keepdims=True)
    heading = abs(y[:, :, None] - GOALS)
    J = heading + 0.25 * abs(r[:, :, None])
    diff = J[:, 1] - J[:, 0]
    R = regret(J)
    aligned = regret(abs((y - c + c.mean())[:, :, None] - GOALS) + 0.25 * abs(r[:, :, None]))
    tie = (abs(diff) <= 1).any(0)
    both = ((diff.min(1) < -1) & (diff.max(1) > 1)).all()
    return dict(
        y=y,
        r=r,
        c=c[:, 0],
        d=y[:, 1] - y[:, 0],
        heading=heading,
        J=J,
        choice=diff < -1e-9,
        R=R,
        W=R.max(),
        tie=tie,
        agree=~tie & (R <= 1),
        space=both,
        aligned=aligned,
    )


def summarize(a, scores, passed):
    s = a[a.S].copy()
    s["W"] = [scores[i]["W"] for i in s.index]
    s["large"] = s.W > 1
    n = a.groupby("day").size()
    g = s.groupby("day")
    size = g.size().reindex(n.index, fill_value=0)
    q = g.large.sum().reindex(n.index, fill_value=0)
    enough = ((size >= 3) & (g.fid.nunique() >= 2)).sum()
    result = dict(
        n=len(s),
        days=len(g),
        adequate=int(enough),
        q=int(q.sum()),
        lower=(q / n).mean(),
        upper=((q + n - size) / n).mean(),
    )
    curve = None
    if len(s):
        w = 1 / (g.W.transform("size") * len(g))
        order = s.W.argsort().to_numpy()

        def quant(p):
            return s.W.iloc[order[np.searchsorted(w.iloc[order].cumsum(), p)]]

        def avg(key):
            return w.values @ np.stack([z[key] for z in map(scores.get, s.index)])

        R = np.stack([scores[i]["R"] for i in s.index])
        old = R > 1
        gone = old & (np.stack([scores[i]["aligned"] for i in s.index]) <= 1)
        curve = np.array([avg("agree"), avg("tie"), w.values @ old])
        result.update(
            main=(q / size).mean(),
            median=quant(0.5),
            p90=quant(0.9),
            maximum=s.W.max(),
            space=avg("space"),
            grid=curve[2].mean(),
            tie=curve[1].mean(),
            agree=curve[0].mean(),
            removed=int(gone.sum()),
            original=int(old.sum()),
            fraction=(w.values @ gone.mean(1)) / curve[2].mean() if old.any() else None,
        )
    result["route"] = (
        1
        if not passed
        else 2
        if len(s) < 20 or enough < 4
        else 3
        if (q > 0).sum() >= 2
        else 4
        if result["space"] < 0.5
        else 5
    )
    return result, curve


def coverage(a, scores, df, neighbors, obs, ev):
    rows = []
    for day, h in a.groupby("day"):
        for mode in [0, 3, 15]:
            b = h if not mode else h[h["mode"] == mode]
            s = b[b.S]
            row = dict(
                day=day,
                mode=mode,
                n=len(b),
                flights=b.fid.nunique(),
                A=(b.A > 0).sum(),
                B=(b.B > 0).sum(),
                both=b.both.sum(),
                valid=b.valid.sum(),
                both_valid=(b.both & b.valid).sum(),
                paths=b.steps.sum(),
                S=len(s),
                S_flights=s.fid.nunique(),
                q=sum(scores[i]["W"] > 1 for i in s.index),
                space=sum(scores[i]["space"] for i in s.index),
            )
            for label, ix in [
                ("mid", b.index),
                ("high", ev.index[(ev.day == day) & ~ev.mid & ((mode == 0) | (ev["mode"] == mode))]),
            ]:
                for k, name in enumerate(["held", "returned", "other"]):
                    row[label + "_" + name] = (obs.loc[ix] == k).sum()
            for j, label in enumerate("AB"):
                ids = {int(k) for i in b.index for k in neighbors[i][0][j]}
                for col in ["day", "fid"]:
                    row[label + "_" + col] = "/".join(map(str, sorted(set(df.loc[list(ids), col]))))
            for key in ["GA", "GB", "NA", "NB"]:
                row[key + "_missing"] = (b[key] > 0).sum()
                for suffix in ["_out", "_fail"]:
                    row[key + suffix] = b[key + suffix].sum()
            rows.append(row)
    return pd.DataFrame(rows)


def draw(out, cov, curve):
    facts = pd.read_csv(out / "facts.csv")
    f = facts[facts["sample"] == "mid"]
    rms = np.sqrt((f.set_index(["kind", "day"])[["roll", "yaw"]] ** 2).groupby(level=0).mean())
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.35]}, layout="constrained"
    )
    ax, b, c = axes
    colors = ["#126860", "#aab7c7", "#cb4b29"]
    for i, col in enumerate(["roll", "yaw"]):
        ax.bar(
            np.arange(5) + 0.36 * (i - 0.5),
            rms.loc[["O", "GC", "GF", "NC", "NF"], col],
            0.36,
            label=col,
            color=colors[i],
        )
    ax.set(
        xticks=range(5),
        xticklabels=["O", "G-C", "G-F", "N-C", "N-F"],
        ylabel="Trajectory RMSE (deg)",
        title="1   Factual replay  /  414 starts",
    )
    ax.legend(frameon=False)
    h = cov[cov["mode"] == 0]
    for key, color in [("n", colors[1]), ("S", colors[0]), ("q", colors[2])]:
        b.bar(h.day.astype(str), h[key], label=key, color=color)
    b.set(title="2   Coverage by September day", ylabel="Events")
    b.set_ylim(0, 112)
    b.legend(frameon=False, ncol=3, loc="upper right")
    if curve is not None:
        c.stackplot(GOALS, curve * 100, colors=colors, labels=["Agree", "Near tie", "Conflict"])
        c.set(
            title="3   Decisions on common support",
            ylim=(0, 100),
            xlim=(0, 30),
            xlabel="Directed heading goal (deg)",
            ylabel="Day-balanced share (%)",
        )
        c.legend(loc="lower center", bbox_to_anchor=(0.5, -0.39), frameon=False, ncol=3)
    else:
        c.bar(h.day.astype(str), h.n - h.both)
        c.set_title("Missing paired prefixes")
    for p in axes:
        p.spines[["right", "top"]].set_visible(False)
    fig.savefig(out / "decision.png", dpi=180)
