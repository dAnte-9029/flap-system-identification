"""Plot only published cohort summaries."""
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import pandas as pd
import numpy as np
from e37_data import OUT


def main():
    font = font_manager.FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    df = pd.read_csv(OUT / "summary.csv").set_index("scoring")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.76, bottom=0.16, wspace=0.4)
    ink = "#18324a"
    fig.text(
        0.035,
        0.91,
        "E37   |   延长窗口增加完成机会，按期限换计划的收益有限",
        fontproperties=font,
        fontsize=17,
        color=ink,
    )
    for ax, keys, labels, title, lim in zip(
        axes,
        [["T", "E", "W2", "W3"], ["JS", "JL", "JM", "JC"]],
        [
            ["T   单点", "E   末三点", "W2   两秒", "W3   三秒"],
            ["S   短计划", "L   长计划", "M   折中", "C   已知期限"],
        ],
        ["事后可双完成的比例 F（%）", "锁定计划后，等权双完成率 J（%）"],
        [38, 8.8],
    ):
        y = np.arange(4)
        for mode, dy, color in [("offset", -0.18, "#087c80"), ("raw", 0.18, "#b45a26")]:
            values = df.loc[mode, keys].astype(float) * 100
            ax.barh(y + dy, values, 0.31, color=color, label=mode)
            for j, value in enumerate(values):
                ax.text(
                    value + lim * 0.015,
                    j + dy,
                    f"{value:.3f}",
                    va="center",
                    color=color,
                    fontsize=9,
                )
        ax.set_yticks(y, labels, fontproperties=font)
        ax.invert_yaxis()
        ax.set_xlim(0, lim)
        ax.set_title(
            title, fontproperties=font, fontsize=12, pad=12, loc="left", color=ink
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e3eaed")
    axes[0].legend(loc="upper right", frameon=False)
    fig.text(0.035, 0.035, "S15   |   143 个起点，7 日等权", fontproperties=font, color=ink)
    fig.text(
        0.55,
        0.035,
        "V（百分点）    "
        + "       ".join(f"{mode}  {df.at[mode,'V']*100:+.3f}" for mode in df.index),
        fontproperties=font,
        color=ink,
    )
    fig.savefig(OUT / "deadline.png", dpi=190)


if __name__ == "__main__":
    main()
