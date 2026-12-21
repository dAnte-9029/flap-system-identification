import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

t = pd.read_csv("curves.csv")
t = t[t.band.str.isnumeric()].copy()
t["ms"] = t.band.astype(int)
fig, axes = plt.subplots(2, 3, figsize=(13, 6.8), layout="constrained")
styles = {
    "WH": ("#999999", "--"),
    "F4": ("#8453ae", "--"),
    "F": ("#132b4a", "-"),
    "A": ("#008875", "-"),
    "B": ("#e37719", "-"),
    "C": ("#bd335b", "-"),
}
for ax, (key, title) in zip(
    axes.flat,
    [
        ("speed", "Speed (m/s)"),
        ("rate", "Angular rate (rad/s)"),
        ("vD", "Down velocity (m/s)"),
        ("p", "p (rad/s)"),
        ("q", "q (rad/s)"),
        ("r", "r (rad/s)"),
    ],
):
    for n, (c, ls) in styles.items():
        g = t[(t.model == n) & (t.ms <= 520)].sort_values("ms")
        ax.plot(g.ms, g[key], color=c, ls=ls, label=n, lw=1.7)
    i = 20 if ax in axes[0] else 120
    ax.axvspan(i, i + 80, color="#3468a2", alpha=0.08)
    ax.set_xticks([20, 100, 180, 260, 340, 420, 500])
    ax.set_title(title, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.15)
axes[0, 0].legend(ncol=3, frameon=False, fontsize=8)
fig.suptitle("Mission V27   |   Development RMSE by lead   •   shaded scoring window")
fig.supxlabel("Lead (ms)")
fig.savefig("curves.png", dpi=165)
