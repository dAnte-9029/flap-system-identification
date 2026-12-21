import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.16,
        "savefig.dpi": 170,
    }
)
peaks = np.array([100, 180, 340, 660])
colors = ["#23395b", "#07856d", "#ca5115"]
fig, axes = plt.subplots(3, 4, figsize=(13, 7), sharey="row", layout="constrained")
for row, (split, mode, title) in enumerate(
    [
        ("dev", "copy", "Dev · first token"),
        ("train", "copy", "Held dates · first token"),
        ("dev", "zero", "Dev · zero token"),
    ]
):
    x = pd.read_csv(split + "_curve.csv").set_index(["model", "ms"]).RC
    for ax, k in zip(axes[row], peaks):
        for j, n in enumerate(["W", mode + "1", mode + "2"]):
            v = x.loc[n].loc[k - 60 : k + 40]
            ax.plot(v.index, v, ".-", color=colors[j], label="W" if not j else f"m = {j}")
            ax.scatter(k - 20 * j, v[k - 20 * j], color=colors[j], s=42, zorder=4)
        ax.set_xticks([k - 40, k - 20, k])
        if k == 100:
            ax.set_ylabel(title + "\nRoll closure (mrad)")
        if row == 0:
            ax.set_title(f"Original peak at {k} ms")
axes[0, 3].legend(frameon=False)
fig.supxlabel("Lead (ms)   •   dots mark expected locations")
fig.savefig("shift.png")
fig, axs = plt.subplots(2, 1, figsize=(11, 6), layout="constrained")
layers = pd.read_csv("layers.csv")
for ax, key in zip(axs, ["conv", "norm"]):
    for d, v in layers.groupby("dilation"):
        y = v.set_index("ms")[key]
        line = ax.plot(y.index, y, label=f"d = {d}")[0]
        idx = np.array([d, 2 * d]) * 20 + 20
        ax.scatter(idx, y[idx], color=line.get_color())
    ax.set_ylabel("Adjacent RMS")
    ax.set_title(
        ("Dilated convolution" if key == "conv" else "After residual and normalization")
        + "   •   dots mark direct switches",
        loc="left",
    )
    ax.set_xticks([40, 100, 180, 260, 340, 420, 500, 580, 660, 740, 820, 900, 980])
axs[0].legend(ncol=5, frameon=False, loc="upper right")
axs[1].set_xlabel("Lead (ms)")
fig.savefig("layers.png")
fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
x = pd.read_csv("effects.csv.gz").query("band=='120-200'")
for ax, a in zip(axs, "pq"):
    z = x[x.metric == a].set_index("term")
    for i, n in enumerate(
        ["static24", "static4", "advance24", "advance4", "J_static", "J_advance", "J_total"]
    ):
        r = z.loc[n]
        ax.plot([r.lo, r.hi], [i, i], lw=2, color=colors[0])
        ax.scatter(r["mean"], i, color=colors[2 if i >= 4 else 1], zorder=4)
    ax.set_yticks(
        range(7),
        [
            "Static · 24",
            "Static · 4",
            "Advance · 24",
            "Advance · 4",
            "J static",
            "J advance",
            "J total",
        ],
    )
    ax.invert_yaxis()
    ax.axvline(0, color="gray", ls=":")
    ax.set_title(a + "   |   120–200 ms", loc="left")
    ax.set_xlabel("RMSE decrease or interaction (rad/s)")
fig.suptitle("Paired effects with 95% nested bootstrap intervals")
fig.savefig("interaction.png")
