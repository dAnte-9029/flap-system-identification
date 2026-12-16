"""Aggregate figure, with no per-event data."""
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd
from e36_data import OUT


def main():
    cn = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    ink, blue, amber = "#17344c", "#1e6582", "#b45227"
    intervals = pd.read_csv(OUT / "intervals.csv").query("day==0").set_index("scoring")
    summary = pd.read_csv(OUT / "summary.csv").set_index("scoring")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13, 5.8), gridspec_kw={"width_ratios": [1, 1.1]}
    )
    fig.subplots_adjust(left=0.113, right=0.98, bottom=0.19, top=0.73, wspace=0.29)

    def label(x, y, text, size=11, color=ink):
        fig.text(x, y, text, fontproperties=cn, fontsize=size, color=color)

    label(0.028, 0.91, "E36    从揭晓时刻计角，共同前段的可达率如何变化？", 18)
    label(0.03, 0.82, "可达率变化的分解（百分点）", 13)
    label(0.55, 0.82, "从可达到双命中（%）", 13)
    label(0.03, 0.762, "■  共同偏移", 11, blue)
    label(0.16, 0.762, "■  原始 P", 11, amber)
    label(0.55, 0.762, "■  原任务 A", 11, blue)
    label(0.68, 0.762, "■  剩余转角 R", 11, amber)
    for j, (mode, color) in enumerate(zip(("offset", "raw"), (blue, amber))):
        r = intervals.loc[mode]
        for i, v in enumerate(
            [r.range_gain, r.union_change, r.grid_change, r.R_F - r.A_F]
        ):
            pos = i + 0.36 * (j - 0.5)
            left.barh(pos, 100 * v, 0.30, color=color)
            left.text(
                100 * v + 0.045 * np.sign(v),
                pos,
                f"{100*v:+.3f}",
                va="center",
                ha="right" if v < 0 else "left",
                fontsize=10,
                color=color,
            )
    left.axvline(0, color="#8298a5", lw=0.9)
    left.axhline(2.5, color="#ccd5de", lw=0.9)
    left.set_yticks(
        range(4), ["范围外长度净减少", "并集长度变化", "整数网格效应", "净变化 ΔF"], fontproperties=cn
    )
    left.set(xlim=(-2.75, 1.22), ylim=(3.55, -0.55), xticks=[-2, -1, 0, 1])
    for mode, base in zip(("offset", "raw"), (0, 5)):
        r = summary.loc[mode]
        for task, dx, color in [("A", -0.20, blue), ("R", 0.20, amber)]:
            v = 100 * r[
                [task + "_F", task + "_Q", task + "0_H", task + "1_H"]
            ].to_numpy(float)
            right.bar(base + np.arange(4) + dx, v, width=0.37, color=color)
        right.text(
            base + 1.5,
            15.2,
            "共同偏移" if not base else "原始 P",
            fontproperties=cn,
            ha="center",
            color=ink,
        )
    right.set_xticks([0, 1, 2, 3, 5, 6, 7, 8], ["F", "Q", "H0", "H1"] * 2)
    right.set(ylim=(0, 16.5), yticks=range(0, 16, 3))
    for ax, axis in [(left, "x"), (right, "y")]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=ink)
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color="#e4e9ee")
    label(0.03, 0.067, "左图为 R 减 A，固定前段只平移，前段之间的重叠可变化。", 10)
    label(0.525, 0.067, "F  共同前段可行     Q  所选前段可行     H0  预选双命中     H1  反馈双命中", 10)
    fig.savefig(OUT / "coverage.png", dpi=190)


if __name__ == "__main__":
    main()
