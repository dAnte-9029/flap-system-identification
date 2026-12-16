"""Separate added reachability from rescue at the original B timing."""
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import pandas as pd
import numpy as np
from e42_replay import OUT


def main():
    font = font_manager.FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    daily = pd.read_csv(OUT / "daily.csv").query("stream=='offset'")
    total = pd.read_csv(OUT / "summary.csv").query("stream=='offset'")
    a = pd.concat([daily, total], ignore_index=True)
    y = np.arange(len(a))
    ink, teal, blue, rust = "#18354b", "#007f78", "#476b9c", "#b8582b"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 6))
    fig.subplots_adjust(left=0.08, right=0.975, top=0.76, bottom=0.23, wspace=0.19)
    fig.text(
        0.035,
        0.91,
        "E42   |   一次等积分修正的两种事后机会",
        fontproperties=font,
        fontsize=18,
        color=ink,
    )
    fig.text(
        0.035,
        0.847,
        "P offset，分母为全部目标格，单位为百分点。绿色部分同时属于两个集合，两图不能相加。",
        fontproperties=font,
        color=ink,
    )
    limit = max(100 * a.delta.max(), 100 * a.R_B.max(), 100 / 21) * 1.24
    for ax, title, key, color, label in [
        (left, "旧库全部失败，修正后新增的目标 Δ", "R_joint", blue, "还须更换首次时机"),
        (right, "固定 B 首次时机后可挽回的失败", "R_old", rust, "旧库换时机已有解"),
    ]:
        ax.set_title(
            title, fontproperties=font, color=ink, fontsize=12, pad=12, loc="left"
        )
        ax.set_yticks(
            y, [f"{int(v)} 日" for v in daily.day] + ["日等权"], fontproperties=font
        )
        ax.set_ylim(7.55, -0.6)
        ax.set_xlim(0, limit)
        ax.axhspan(6.5, 7.5, color="#edf3f6")
        ax.tick_params(length=0, colors=ink)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2eaed")
        new = a.R_new * 100
        extra = a[key] * 100
        ax.barh(y, new, height=0.51, color=teal, label="B 后直接新增")
        ax.barh(y, extra, left=new, height=0.51, color=color, label=label)
        for j, value in enumerate(new + extra):
            ax.text(
                value + limit * 0.015,
                j,
                f"{value:.3f}",
                color=ink,
                va="center",
                fontsize=9,
                weight="bold" if j == 7 else "normal",
            )
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.075),
            ncol=2,
            frameon=False,
            prop=font,
        )
    left.axvline(100 / 21, ls="--", lw=1, color="#435769")
    fig.text(
        0.037,
        0.035,
        "左图虚线为全体新增机会的研究门槛 1/21（4.762 点）。各上限均允许预知本格未来。",
        fontproperties=font,
        color=ink,
    )
    fig.savefig(OUT / "opportunities.png", dpi=190)


if __name__ == "__main__":
    main()
