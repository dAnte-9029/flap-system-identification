"""Plot aggregates only. Left bars use all tasks as the denominator."""
import json
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import pandas as pd
from e34_lock import OUT


def main():
    font = FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    blue, orange, ink = "#20557d", "#c35b24", "#19344b"
    geo = pd.read_csv(OUT / "geometry.csv").set_index("scoring")
    score = pd.read_csv(OUT / "summary.csv").set_index(["weight", "scoring"])
    R = json.loads((OUT / "decision.json").read_text())["R"]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13, 5.7), gridspec_kw={"width_ratios": [1.12, 1]}
    )
    fig.subplots_adjust(left=0.143, right=0.98, top=0.72, bottom=0.19, wspace=0.43)

    def label(x, y, text, size=11, color=ink):
        fig.text(x, y, text, fontproperties=font, fontsize=size, color=color)

    label(0.032, 0.91, "E34    保持每日频率，重新配对能多保留多少双目标任务？", 18)
    label(0.032, 0.815, "均匀基准下的无解来源", 14)
    label(0.57, 0.815, "共同前段可行率 F 与前段选择增量 G", 14)
    for ax in [left, right]:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e3e9ef")
        ax.tick_params(length=0, pad=7, colors=ink)
    for j, (mode, color) in enumerate(zip(["offset", "raw"], [blue, orange])):
        label(0.032 + j * 0.12, 0.764, "■  " + ["共同偏移", "原始 P"][j], 11, color)
        for i, k in enumerate(["span", "gap", "roll", "range", "integer", "mismatch"]):
            y = i + (j - 0.5) * 0.38
            val = geo.loc[mode, k] * 100
            left.barh(y, val, 0.31, color=color)
            left.text(val + 1, y, f"{val:.2f}%", va="center", color=color)
    left.set_yticks(
        range(6),
        ["转角分离不够", "离散间隙", "终端滚转限制", "目标范围限制", "整数网格限制", "本格中心不匹配"],
        fontproperties=font,
    )
    left.set(xlim=(0, 71), ylim=(5.55, -0.55))
    left.set_xticks([0, 20, 40, 60], ["0%", "20%", "40%", "60%"])
    for j, (key, color) in enumerate(zip(["w0", "wN"], ["#607c90", "#11796f"])):
        label(0.57 + j * 0.14, 0.764, "■  " + ["均匀配对 w0", "起点重配 wN"][j], 11, color)
        for i, (metric, mode) in enumerate(
            [("F", "offset"), ("F", "raw"), ("G", "offset"), ("G", "raw")]
        ):
            y = i + (j - 0.5) * 0.36
            val = 100 * score.loc[(key, mode), metric]
            right.barh(y, val, 0.29, color=color)
            right.text(
                val - 0.28,
                y,
                f"{val:.2f}%",
                va="center",
                ha="right",
                color="white",
                fontweight="bold",
            )
            if j == 0:
                threshold = val + 100 / 21 if metric == "F" else 5
                right.vlines(
                    threshold, i - 0.38, i + 0.38, color=orange, lw=1.6, ls="--"
                )
    right.set(ylim=(3.48, -0.48), xlim=(0, 22))
    right.set_yticks(
        range(4), ["F  共同偏移", "F  原始 P", "G  共同偏移", "G  原始 P"], fontproperties=font
    )
    right.set_xticks([0, 5, 10, 15, 20], ["0%", "5%", "10%", "15%", "20%"])
    label(0.032, 0.087, "左图各类以全部任务为分母，七日等权。右图虚线为各项全体门槛。", 10)
    label(
        0.57,
        0.078,
        f"最小余量（百分点）    wN  {100*R['wN']:+.3f}      事后上限  {100*R['star']:+.3f}",
        13,
    )
    fig.savefig(OUT / "pairing.png", dpi=180)


if __name__ == "__main__":
    main()
