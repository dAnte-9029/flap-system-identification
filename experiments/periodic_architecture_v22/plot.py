"""Render the two-panel figure directly from the seed means."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
mpl.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.linewidth": .75,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.direction": "out", "ytick.direction": "out"})
data = pd.read_csv(HERE / "results.csv").query("seed=='mean'")
fig, panels = plt.subplots(1, 2, figsize=(7.25, 3.45))
fig.subplots_adjust(left=.09, right=.98, bottom=.16, top=.86, wspace=.23)
styles = [("R05", "0.5 s", "o", "--"), ("R10", "1.0 s", "s", "-."),
          ("R20", "2.0 s", "^", "-")]
for ax, model, title, colors in zip(
        panels, ("tcn", "transformer"), ("(a) TCN", "(b) Transformer"),
        [("#489F91", "#007965", "#003F38"), ("#CD6799", "#A22D6B", "#5D153C")]):
    scores = data[data.model == model].pivot(
        index="training_s", columns="reset", values="relative_score")
    ax.set_title(title, fontsize=11, pad=10)
    ax.set_xlabel("Training horizon (s)")
    ax.set_xticks(scores.index)
    ax.set_xlim(.42, 2.08)
    ax.grid(axis="y", color=".90", lw=.6)
    ax.set_axisbelow(True)
    if model == "tcn":
        ax.set_ylim(.28, .70)
        ax.set_ylabel("Normalized error score")
    else:
        ax.set_ylim(.24, 1.60)
        zoom = ax.inset_axes([.50, .61, .46, .35])
        zoom.set_title("R05 and R10 detail", fontsize=7.5, pad=3)
        zoom.set(ylim=(.32, .39), xlim=(.92, 2.08),
                 xticks=[1., 1.5, 2.], yticks=[.33, .35, .37, .39])
        zoom.tick_params(labelsize=7, length=2, pad=2)
        zoom.grid(axis="y", color=".91", lw=.5)
    for color, (key, label, marker, line) in zip(colors, styles):
        kwargs = dict(color=color, marker=marker, ls=line,
                      markerfacecolor=color if key == "R20" else "white")
        ax.plot(scores.index, scores[key], label=f"{key} ({label})", **kwargs,
                lw=1.55, ms=5, mew=1.15)
        if model == "transformer" and key != "R20":
            zoom.plot(scores.index[1:], scores[key].iloc[1:], **kwargs, lw=1, ms=3)
    if model == "tcn":
        ax.legend(loc="upper right", frameon=True, framealpha=1, edgecolor="none", fontsize=8.5, handlelength=3)
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"reinitialization.{ext}", dpi=450)
