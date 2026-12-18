import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

e = pd.read_csv("effects.csv.gz")
b = pd.read_csv("beats.csv.gz")
palette = {"L0": "#b14d21", "LH": "#197976", "J": "#344990"}
fig, axs = plt.subplots(3, 2, figsize=(11, 10), layout="constrained")
for ax, c in zip(axs[:2].flat, ["p", "q", "speed", "rate"]):
    for term, color in palette.items():
        z = e[(e.metric == c) & (e.term == term)].copy()
        z["ms"] = pd.to_numeric(z.band, errors="coerce")
        z = z.dropna().sort_values("ms")
        ax.plot(z.ms, z["mean"], color=color, label=term)
        ax.fill_between(z.ms, z.lo, z.hi, color=color, alpha=0.13)
    ax.axhline(0, c="k", lw=0.6)
    ax.axvline(500, c="grey", ls=":")
    ax.axvspan(120, 200, color="grey", alpha=0.09)
    ax.set(
        xlim=(10, 550), xlabel="Lead (ms)", ylabel=c + (" (m/s)" if c == "speed" else " (rad/s)")
    )
    ax.legend(ncol=3, fontsize=8)
for ax, c in zip(axs[2], "pq"):
    metrics = ["mean2", "sync", "residual", "sync_after_line"]
    for j, (term, color) in enumerate(palette.items()):
        a = b[(b.axis == c) & (b.term == term) & (b.beat == 1)].set_index("metric").loc[metrics]
        ax.errorbar(
            np.arange(4) + 0.16 * (j - 1),
            a["mean"],
            yerr=[a["mean"] - a.lo, a.hi - a["mean"]],
            fmt="o",
            capsize=3,
            color=color,
        )
    ax.axhline(0, c="k", lw=0.6)
    ax.set_xticks(np.arange(4), ["Mean²", "Sync", "Residual", "Detrended sync"])
    ax.set_ylabel(c + " first beat (rad²/s²)")
fig.suptitle("Compression costs L0, LH and mitigation J = L0 − LH   |   paired 95% intervals")
fig.savefig("effects.png", dpi=160)
fig, axs = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
t = pd.read_csv("terms.csv")
l = pd.read_csv("learning.csv")
for n, sub in l.groupby("model"):
    for ax, key in zip(axs[0], ["l2", "local_norm"]):
        a = sub.groupby("step")[key].agg(["mean", "min", "max"])
        ax.plot(a.index, a["mean"], label=n)
        ax.fill_between(a.index, a["min"], a["max"], alpha=0.15)
        ax.set(xlabel="Optimizer step", ylabel=key)
        ax.legend()
for ax, c in zip(axs[1], "pq"):
    for n, ls in [("F", "-"), ("F4", "--")]:
        a = t[(t.model == n) & (t.axis == c)].groupby("ms").mean(numeric_only=True)
        for key, color in zip(
            ["D2", "H2", "twice_DH", "gain"], ["#c26025", "#247673", "#6a5ba8", "#333333"]
        ):
            ax.plot(a.index, a[key], ls=ls, color=color, label=n + " " + key)
    ax.set(xlabel="Lead (ms)", ylabel=c + " (rad²/s²)")
    ax.axhline(0, c="k", lw=0.5)
    ax.legend(fontsize=7, ncol=2)
fig.suptitle("Training across seeds and frozen pre-gate components with gated gain")
fig.savefig("diagnostics.png", dpi=150)
