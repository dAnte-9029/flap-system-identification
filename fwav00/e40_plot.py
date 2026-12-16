"""Plot the two day-level contrasts and the signed five-term identity."""
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import pandas as pd
import numpy as np
from e40_fit import OUT


def main():
    font = font_manager.FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    s = pd.read_csv(OUT / "summary.csv", index_col=0).G * 100
    d = (
        pd.read_csv(OUT / "daily.csv").pivot(index="day", columns="metric", values="G")
        * 100
    )
    ink, teal, orange, muted = "#16354b", "#007d75", "#bc512f", "#527490"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.9))
    fig.subplots_adjust(left=0.082, right=0.975, wspace=0.31, top=0.76, bottom=0.19)
    fig.text(
        0.033,
        0.905,
        "E40   |   见过评分日的规则在七个外折中都获得更高的相对收益",
        fontproperties=font,
        fontsize=17,
        color=ink,
    )
    fig.text(
        0.033,
        0.846,
        "相对收益为学习门槛 A 与定时 B 的末三点达标率之差。两图单位均为百分点。",
        fontproperties=font,
        color=ink,
    )
    for ax, title in [(left, "同日配对与情景复用的逐日对照"), (right, "校准内与原配对的收益差额")]:
        ax.set_title(
            title, loc="left", pad=15, fontproperties=font, fontsize=12, color=ink
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e4ebee")
        ax.axvline(0, color=ink, lw=0.8)
    left.axvline(1, color="#879aa8", ls="--", lw=1)
    left.axhspan(6.5, 7.5, color="#eef3f6")
    left.set_yticks(
        np.arange(8), [f"{v} 日" for v in d.index] + ["日等权"], fontproperties=font
    )
    left.set_ylim(7.5, -0.55)
    left.set_xlim(-1.5, 3.05)
    for name, col, label, shift in [
        ("L_pair", orange, "同日全配对 − 原配对", -0.155),
        ("L_reuse", teal, "见过 − 未见过", 0.155),
    ]:
        values = np.r_[d[name], s[name]]
        left.scatter(
            values, np.arange(8) + shift, s=34, color=col, label=label, zorder=3
        )
        for i, v in enumerate(values):
            left.text(
                v + (0.08 if v >= 0 else -0.08),
                i + shift,
                f"{v:+.3f}",
                ha="left" if v >= 0 else "right",
                va="center",
                fontsize=9,
                color=col,
            )
    left.legend(
        frameon=False,
        ncol=2,
        prop=font,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.075),
    )
    right.set_yticks(
        range(6), ["情景复用", "日期差异", "拟合规模", "供体范围", "起点配对", "总差额"], fontproperties=font
    )
    right.set_ylim(5.55, -0.55)
    right.set_xlim(0, 4.25)
    for i, k in enumerate(["L_reuse", "L_day", "L_size", "L_pool", "L_pair", "gap"]):
        v = s[k]
        color = {"L_reuse": teal, "L_pair": orange, "gap": ink}.get(k, muted)
        right.barh(i, v, 0.48, color=color)
        right.text(v + 0.07, i, f"{v:+.3f}", va="center", color=color, fontsize=10)
    fig.text(
        0.572, 0.074, "总差额 = 五项之和。左图虚线为全体差值的 1 点门槛。", fontproperties=font, color=ink
    )
    fig.savefig(OUT / "contrasts.png", dpi=190)


if __name__ == "__main__":
    main()
