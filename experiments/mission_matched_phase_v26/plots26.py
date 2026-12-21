import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.16,
        "font.size": 10,
        "savefig.dpi": 170,
    }
)
palette = ["#465a7d", "#007668", "#be5018"]
x = pd.read_csv("effects.csv.gz")
p = x.query("band=='120-200'")
p[p.metric.isin(["p", "q", "p2", "q2"])].to_csv("primary.csv", index=False)
b = pd.read_csv("beats.csv.gz")
b[b.term.isin(["A24", "A4", "J_old", "R24", "R4", "J_matched", "J_diff"])].to_csv(
    "harmonics.csv", index=False
)


def draw(ax, table, labels, title):
    v = table.set_index("term").loc[labels]
    for j, row in enumerate(v.itertuples()):
        color = palette[
            2
            if row.Index == "J_diff"
            else int(row.Index.startswith("R") or row.Index == "J_matched")
        ]
        ax.plot([row.lo, row.hi], [j, j], color=color, lw=2)
        ax.scatter(row.mean, j, color=color, zorder=3)
    ax.axvline(0, color="#777777", ls=":")
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_title(title, loc="left")


fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", height_ratios=[4, 3])
for j, a in enumerate("pq"):
    draw(
        axes[0, j], p[p.metric == a], ["A24", "R24", "A4", "R4"], a + "   |   Static minus rotated"
    )
    draw(
        axes[1, j],
        p[p.metric == a],
        ["J_old", "J_matched", "J_diff"],
        a + "   |   Interaction and its change",
    )
    axes[1, j].set_xlabel("RMSE contrast (rad/s)")
fig.suptitle("120–200 ms    •    Paired 95% intervals    •    J_diff = J_old − J_matched")
fig.savefig("matched.png")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
for ax, a in zip(axes, "pq"):
    draw(
        ax,
        b.query("beat==1 and metric=='sync' and axis==@a"),
        ["A24", "R24", "A4", "R4", "J_old", "J_matched", "J_diff"],
        a + "   |   Beat 1",
    )
    ax.set_xlabel("Synchronous MSE contrast (rad/s)²")
fig.suptitle("First and second harmonics   •   Paired 95% intervals")
fig.savefig("sync.png")
fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
day = pd.read_csv("effects_date.csv.gz").query("band=='120-200'")
for ax, a in zip(axes, "pq"):
    v = day.pivot(index="date", columns="term", values=a)
    for i, n in enumerate(["R24", "R4", "J_matched"]):
        ax.bar(np.arange(5) + (i - 1) * 0.23, v[n], 0.23, label=n, color=palette[i])
    ax.set_xticks(range(5), [d[5:] for d in v.index])
    ax.set_ylabel(a + "   (rad/s)")
axes[0].legend(frameon=False)
fig.suptitle("Development dates   |   120–200 ms")
fig.savefig("dates.png")
