import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

means = pd.read_csv("means.csv")
effects = pd.read_csv("effects.csv.gz")
fig, axes = plt.subplots(3, 2, figsize=(11, 9), layout="constrained")
for j, c in enumerate("pq"):
    for n in ["W", "WD", "WH", "F"]:
        t = means[means.model == n]
        x = pd.to_numeric(t.band, errors="coerce")
        a = t.loc[x.notna()].assign(ms=x).sort_values("ms")
        axes[0, j].plot(a.ms, a[c], label=n)
    for term in ["G0", "GD", "I"]:
        t = effects[(effects.metric == c) & (effects.term == term)]
        x = pd.to_numeric(t.band, errors="coerce")
        a = t.loc[x.notna()].assign(ms=x).sort_values("ms")
        line = axes[1, j].plot(a.ms, a["mean"], label=term)[0]
        axes[1, j].fill_between(a.ms, a.lo, a.hi, color=line.get_color(), alpha=0.14)
    for i in range(2):
        ax = axes[i, j]
        ax.axvspan(120, 200, color="0.3", alpha=0.07)
        ax.axvline(500, ls=":", c="k")
        ax.legend(ncol=4, fontsize=8)
        ax.set(xlabel="Lead (ms)", ylabel=c + [" RMSE", " gain"][i] + " (rad/s)")
    axes[1, j].axhline(0, c="k", lw=0.6)
    df = pd.read_csv("beats.csv.gz")
    a = df[(df.axis == c) & (df.beat == 1)].pivot(index="pair", columns="metric", values="mean")
    a = a.loc[["W-WH", "WD-F", "S-F", "C-F"]]
    for i, k in enumerate(["mean2", "sync", "residual"]):
        axes[2, j].bar(np.arange(4) + 0.22 * (i - 1), a[k], 0.22, label=k)
    axes[2, j].set_xticks(np.arange(4), a.index)
    axes[2, j].legend(fontsize=8)
    axes[2, j].set_ylabel(c + " first beat gain (rad²/s²)")
fig.suptitle("Development   /   pointwise 95% paired intervals   /   F = W+D+H")
fig.savefig("audit.png", dpi=155)
