"""Waterfall of the calibration gap and daily paired replacements."""
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import numpy as np
import pandas as pd
from e39_lock import OUT


def main():
    font = font_manager.FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    a = pd.read_csv(OUT / "summary.csv", index_col=0).loc["offset"] * 100
    d = pd.read_csv(OUT / "offset_daily.csv", index_col=0)
    leave = pd.read_csv(OUT / "offset_deletions.csv", index_col=0)
    ink, good, bad = "#19394e", "#00796f", "#bc512f"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.7, 5.6))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.77, bottom=0.21, wspace=0.26)
    fig.text(
        0.04,
        0.9,
        "E39   |   校准收益在同模型留出日已消失",
        fontproperties=font,
        fontsize=18,
        color=ink,
    )
    fig.text(
        0.04,
        0.84,
        "主评分 offset，单位为百分点。左图从零累加三项差额，右图固定 P 的退出决定，只替换剩余运动。",
        fontproperties=font,
        color=ink,
    )
    for ax, title in [(left, "校准与跨模型收益之差"), (right, "剩余运动替换对相对收益的影响")]:
        ax.set_title(
            title, loc="left", fontproperties=font, fontsize=12, color=ink, pad=14
        )
        ax.tick_params(length=0, colors=ink)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
    left.axhline(0, color=ink, lw=0.85)
    left.grid(axis="y", color="#e2e9ed")
    left.set_ylim(-0.18, 4.18)
    base = 0
    for j, v in enumerate([a.C, a.U, a.R_P, a.gap]):
        if j == 3:
            base = 0
        top = base + v
        color = ink if j == 3 else good if v >= 0 else bad
        left.bar(j, v, bottom=base, width=0.64, color=color)
        left.text(j, max(top, base) + 0.1, f"{v:+.3f}", ha="center", color=color)
        if j < 3:
            left.plot([j + 0.32, j + 0.68], [top, top], color=ink, lw=0.9, ls="--")
        base = top
    left.set_xticks(
        range(4), ["C\n同模型留出", "U\n前段变化", "R_P\n剩余运动", "总差额"], fontproperties=font
    )
    y = np.arange(7)
    right.axvline(0, color=ink, lw=0.9)
    right.axvline(1, color="#778f9e", ls="--", lw=1)
    right.grid(axis="x", color="#e2e9ed")
    right.set_xlim(-4.25, 3.55)
    right.set_ylim(6.6, -0.6)
    right.set_yticks(y, [f"{i} 日" for i in d.index], fontproperties=font)
    for j, v in enumerate(d.R_P * 100):
        color = good if v > 0 else bad
        right.barh(j, v, height=0.48, color=color)
        right.text(
            v + np.sign(v) * 0.09,
            j,
            f"{v:+.3f}",
            color=color,
            ha="left" if v > 0 else "right",
            va="center",
            fontsize=9,
        )
    right.scatter(leave.R_P * 100, y, s=35, color="white", edgecolor=ink, zorder=4)
    fig.text(0.06, 0.055, "总差额 = 校准收益 − P 原收益", fontproperties=font, color=ink)
    fig.text(
        0.53,
        0.055,
        f"柱为当日，空心点为删该日。虚线为 +1 点门槛，整体 {a.R_P:+.3f} 点。",
        fontproperties=font,
        color=ink,
    )
    fig.savefig(OUT / "decomposition.png", dpi=190)


if __name__ == "__main__":
    main()
