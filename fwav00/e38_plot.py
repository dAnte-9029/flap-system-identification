"""Daily transfer and the two directions of change under offset."""
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import numpy as np
import pandas as pd
from e38_replay import OUT


def main():
    font = font_manager.FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    daily = pd.read_csv(OUT / "daily.csv")
    summary = pd.read_csv(OUT / "summary.csv")

    def values(m):
        return pd.concat(
            [daily[daily.scoring == m], summary[summary.scoring == m]],
            ignore_index=True,
        )

    a, b = values("offset"), values("raw")
    y = np.arange(len(a))
    ink, blue, green, red = "#1b344b", "#4268ab", "#007d75", "#ba4b31"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.8))
    fig.subplots_adjust(left=0.11, right=0.975, top=0.78, bottom=0.17, wspace=0.26)
    fig.text(
        0.04,
        0.91,
        "E38   |   学习退出门槛的收益随日期和评分方式而变",
        fontproperties=font,
        fontsize=17,
        color=ink,
    )
    for ax, title, lim in [
        (left, "A 相对定时 B 的净收益 G（百分点）", 4),
        (right, "offset 下，换时机带来的得失（百分点）", 6.6),
    ]:
        ax.axhspan(6.5, 7.5, color="#eef3f6")
        ax.set_ylim(7.5, -0.5)
        ax.set_xlim(-lim, lim)
        ax.axvline(0, color=ink, lw=0.8)
        ax.set_title(
            title, fontproperties=font, loc="left", pad=12, fontsize=12, color=ink
        )
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dee6eb")
        ax.tick_params(length=0, colors=ink)
        ax.set_yticks(
            y,
            [f"{int(v.day)} 日  ({v.n})" for v in a.iloc[:-1].itertuples()] + ["日等权"],
            fontproperties=font,
        )
    left.axvline(1, linestyle="--", color="#949b9e", lw=1)
    for series, dy, color, name in [
        (a, -0.14, green, "offset"),
        (b, 0.14, blue, "raw"),
    ]:
        left.scatter(series.G * 100, y + dy, color=color, s=36, label=name)
        for j, x in enumerate(series.G * 100):
            left.text(
                x + (0.16 if x >= 0 else -0.16),
                j + dy,
                f"{x:+.2f}",
                color=color,
                fontsize=9,
                va="center",
                ha="left" if x >= 0 else "right",
            )
    left.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.08))
    for col, sign, color, label in [
        ("lost", -1, red, "成功转失败"),
        ("recovered", 1, green, "失败转成功"),
    ]:
        v = sign * a[col] * 100
        right.barh(y, v, 0.54, color=color, label=label)
        for j, x in enumerate(v):
            right.text(
                x + sign * 0.12,
                j,
                f"{x:+.2f}",
                color=color,
                va="center",
                ha="left" if sign > 0 else "right",
                fontsize=9,
            )
    right.legend(
        frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.08), prop=font
    )
    fig.text(
        0.04,
        0.855,
        "括号内为起点数。虚线标出全体收益门槛 +1 点。右图两项相加得到左图的 offset 收益。",
        fontproperties=font,
        fontsize=10,
        color=ink,
    )
    fig.savefig(OUT / "exit.png", dpi=190)


if __name__ == "__main__":
    main()
