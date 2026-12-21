import pandas as pd
import matplotlib.pyplot as plt

t = pd.read_csv("curves.csv")
t = t[t.band.str.isnumeric()].copy()
t["ms"] = t.band.astype(int)
fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
styles = {"F": ("#16395b", "-"), "B-V24": ("#259c99", "--"),
          "F-32": ("#af2846", "-"), "B-V24-32": ("#e69919", "--")}
for ax, (key, label) in zip(axes.flat, [
    ("speed", "Velocity (m/s)"), ("rate", "Angular rate (rad/s)"),
    ("position", "Position (m)"), ("closure_roll", "Roll closure (mrad)"),
    ("closure_pitch", "Pitch closure (mrad)"), ("q", "q (rad/s)")]):
    closure = key.startswith("closure")
    for n, (color, style) in styles.items():
        g = t[t.model == n].sort_values("ms")
        ax.plot(g.ms, g[key] * (1000 if closure else 1), color=color, ls=style, label=n)
    if closure:
        for x in [100, 180, 340, 660]:
            ax.axvline(x, color="grey", lw=.7, ls=":")
    ax.axvspan(480, 520, color="#888888", alpha=.14)
    ax.axvspan(520, 1000, color="#1767ab", alpha=.06)
    ax.set_title(label, loc="left")
    ax.set_xlim(20, 1000)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.14)
axes[0, 0].legend(frameon=False, fontsize=9)
fig.suptitle("Mission V29   |   Development RMSE   •   gate exit in grey, 520–1000 ms in blue")
fig.supxlabel("Lead (ms)")
fig.savefig("curves.png", dpi=165)
