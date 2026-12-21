import pandas as pd
import matplotlib.pyplot as plt

t = pd.read_csv("curves.csv")
t = t[t.band.str.isnumeric()].copy()
t["ms"] = t.band.astype(int)
fig, axes = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
styles = {"V31-A": ("#555555", "--"), "V31-B": ("#1471b8", "-"),
          "V31-C": ("#cf4526", "-"), "B-V24": ("#078466", "--"), "F": ("#603286", ":")}
for ax, (key, label) in zip(axes.flat, [
    ("speed", "Velocity (m/s)"), ("rate", "Angular rate (rad/s)"),
    ("vD", "Down velocity (m/s)"), ("q", "Pitch rate (rad/s)"),
    ("closure_roll", "Roll closure (mrad)"), ("closure_pitch", "Pitch closure (mrad)")]):
    for n, (color, style) in styles.items():
        g = t[t.model == n].sort_values("ms")
        ax.plot(g.ms, g[key] * (1000 if "mrad" in label else 1), color=color, ls=style, label=n)
    if key.startswith("closure"):
        for x in [100, 180, 340]:
            ax.axvline(x, color="grey", lw=.8, ls=":")
    ax.axvspan(480, 520, color="#888888", alpha=.14)
    ax.set_title(label, loc="left")
    ax.set_xlim(20, 520)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.14)
axes[0, 0].legend(frameon=False, fontsize=9, ncol=2)
fig.suptitle("Mission V31   |   Development RMSE   •   shaded region spans 480–520 ms")
fig.supxlabel("Lead (ms)")
fig.savefig("curves.png", dpi=165)
