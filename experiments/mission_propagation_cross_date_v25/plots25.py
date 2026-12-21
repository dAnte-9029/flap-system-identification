from core25 import *
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.17,
        "savefig.dpi": 175,
    }
)
color = ["#23395b", "#07856d", "#c1521a"]
x = pd.read_csv("effects_date.csv.gz").query("band=='120-200'")
day = x.date.unique()
fold = pd.read_csv("support.csv").set_index("date").fold.groupby(level=0).first()
fig, axes = plt.subplots(2, 1, figsize=(12, 6), layout="constrained", sharex=True)
for ax, a in zip(axes, "pq"):
    y = x.pivot(index="date", columns="term", values=a)
    for j, n in enumerate(["A24", "A4", "J_advance"]):
        ax.bar(np.arange(12) + 0.24 * (j - 1), y[n], 0.23, label=n, color=color[j])
    ax.axhline(0, color="black", lw=0.75)
    ax.set_ylabel(a + " (rad/s)")
axes[0].legend(frameon=False, ncol=3, loc="upper left")
axes[1].set_xticks(range(12), [f"{d[5:]}\nfold {fold[d]}" for d in y.index])
fig.suptitle("Held dates   |   120–200 ms RMSE decrease and interaction")
fig.savefig("dates.png")
z = pd.read_csv("beats.csv.gz").query("beat==1 and metric in ['sync','sync_after_line']")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
labels = ["A24", "A4", "J_advance", "J_static", "J_total", "LH"]
for ax, a in zip(axes, "pq"):
    for i, key in enumerate(["sync", "sync_after_line"]):
        v = z[(z.axis == a) & (z.metric == key)].set_index("term").loc[labels]
        ax.errorbar(
            v["mean"],
            np.arange(6) + 0.18 * i,
            xerr=[v["mean"] - v.lo, v.hi - v["mean"]],
            fmt="o",
            ms=4,
            color=color[i],
            label=key,
            capsize=3,
        )
    ax.axvline(0, color="gray", ls=":")
    ax.set_yticks(range(6), labels)
    ax.invert_yaxis()
    ax.set_xlabel(a + "  (rad/s)²")
axes[1].legend(frameon=False, loc="lower right")
fig.suptitle("Beat 1   |   Synchronous error contrasts with 95% intervals")
fig.savefig("sync.png")
x = pd.read_csv("effects.csv.gz").query("term=='LH'")
x = x[x.band.str.isnumeric()].copy()
x["ms"] = x.band.astype(int)
fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
for ax, k in zip(axes.flat, ["speed", "rate", "p", "q", "closure_roll", "closure_pitch"]):
    v = x[x.metric == k].sort_values("ms")
    v = v[v.ms <= 540]
    scale = 1000 if k.startswith("closure") else 1
    ax.plot(v.ms, v["mean"] * scale, color=color[0])
    ax.fill_between(v.ms, v.lo * scale, v.hi * scale, color=color[1], alpha=0.22)
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvspan(120, 200, color=color[2], alpha=0.1)
    ax.axvline(500, color="gray", ls=":")
    ax.set_title(
        k + "  (" + ("mrad" if scale == 1000 else "m/s" if k == "speed" else "rad/s") + ")"
    )
fig.supxlabel("Lead (ms)")
fig.suptitle("F4 − F   |   Positive values indicate higher RMSE with sharing")
fig.savefig("cost.png")
