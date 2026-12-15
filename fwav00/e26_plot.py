"""Plot same-source versus swapped-roll worst cases for the fixed 12 blocks."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import pandas as pd

OUT = Path(__file__).with_name("diagnostics_e26")


def plot():
    font = font_manager.FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    plt.rcParams.update(
        {
            "font.family": font.get_name(),
            "font.size": 11,
            "axes.unicode_minus": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#ced7df",
            "text.color": "#19354c",
            "xtick.color": "#4f6475",
            "ytick.color": "#19354c",
        }
    )
    data = pd.read_csv(OUT / "worst.csv").set_index(["scale", "readout"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    fig.subplots_adjust(top=0.72, bottom=0.18, left=0.15, right=0.97, wspace=0.1)
    fig.text(0.04, 0.91, "E26   |   交换滚转来源后，普通联合读数的辨别率下降", fontsize=17, weight="bold")
    fig.text(
        0.04,
        0.83,
        "各取六个情景的最低正确率    /    新 12 对，5 天，每个情景 4,096 次分配    /    两组中较低者为 W",
        color="#506778",
    )
    for ax, scale, threshold in zip(axes, [1, 1.5], [80, 70]):
        ax.set_title(
            "原误差   λ = 1" if scale == 1 else "压力情景   λ = 1.5", loc="left", pad=13
        )
        ax.set_xlim(20, 86)
        ax.set_ylim(-0.55, 3.75)
        ax.set_yticks(range(4), ["Q   屏蔽滚转差", "J   普通联合", "H   航向重加权", "H0   航向等权"])
        ax.set_xticks(range(20, 90, 10))
        ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.grid(axis="x", color="#e3e9ef")
        ax.tick_params(length=0, pad=6)
        ax.axhspan(-0.5, 0.5, color="#eff6f4")
        ax.axvline(threshold, color="#8e5661", ls="--", lw=1.3)
        ax.text(
            threshold,
            3.5,
            f"{threshold}% 门槛",
            ha="center",
            color="#8e5661",
            bbox=dict(fc="white", ec="none", pad=1),
        )
        for i, key in enumerate(["Q", "J", "H", "H0"]):
            r = data.loc[scale, key]
            for offset, rate, label, color, marker in [
                (0.16, r.same, "同源 NN / PP", "#315e95", "o"),
                (-0.16, r.cross, "交叉 NP / PN", "#b34b20", "D"),
            ]:
                y = i + offset
                ax.hlines(y, 20, rate * 100, color=color, lw=2, alpha=0.48)
                ax.scatter(
                    rate * 100,
                    y,
                    color=color,
                    s=40,
                    marker=marker,
                    label=label if i == 0 else None,
                    zorder=3,
                )
                ax.text(
                    rate * 100 + 1.8,
                    y,
                    f"{rate:.2%}",
                    va="center",
                    color=color,
                    fontsize=10,
                )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    return fig


if __name__ == "__main__":
    plot().savefig(OUT / "readouts.png", dpi=180)
