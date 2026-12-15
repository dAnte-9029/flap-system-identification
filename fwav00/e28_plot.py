"""Compare incremental choice gains and full-denominator switch contributions."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).with_name("diagnostics_e28")


def plot():
    font = font_manager.FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    plt.rcParams.update(
        {
            "font.family": font.get_name(),
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#c5d3df",
            "text.color": "#12344b",
            "xtick.color": "#476075",
            "ytick.color": "#23445d",
            "font.size": 11,
        }
    )
    g = pd.read_csv(OUT / "daily.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.5), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.75, bottom=0.19, wspace=0.11)
    fig.text(0.04, 0.925, "E28   |   连续校正的改对与改错贡献大多抵消", fontsize=18, weight="bold")
    fig.text(
        0.04, 0.852, "两图黑点均为 U 相对 C 多付的损失 Δ，正值有利于 C。括号内为起点数，末行按七日等权。", color="#48647a"
    )
    labels = [f"{d}日  ({n})" for d, n in zip(g.day, g.starts)] + ["七天等权"]

    def series(k):
        return np.r_[g[k], g[k].mean()][::-1]

    pos = np.arange(8)
    for ax, title, columns in zip(
        axes,
        ["逐日增加信息的收益", "逐日改选对总收益的贡献"],
        [
            [
                ("sign_gain", "U → S   符号", "#36659a"),
                ("magnitude_gain", "S → C   幅值", "#bc7426"),
            ],
            [("correct_gain", "改对", "#038278"), ("wrong_gain", "改错", "#bc493b")],
        ],
    ):
        ax.set_title(title, loc="left", pad=13, fontsize=14)
        ax.set_xlim(-0.34, 0.34)
        ax.set_ylim(-0.6, 7.6)
        ax.set_xticks(np.arange(-3, 4) / 10)
        ax.set_yticks(pos, labels[::-1])
        ax.tick_params(length=0, pad=7)
        ax.axhspan(-0.54, 0.54, color="#eaf1f6")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e0e7ec")
        ax.axvline(0, color="#98a9ba")
        for offset, (k, label, color) in zip([0.17, -0.17], columns):
            ax.barh(pos + offset, series(k), height=0.25, color=color, label=label)
        ax.scatter(
            series("delta"),
            pos,
            s=48,
            c="#142435",
            edgecolor="white",
            linewidth=0.8,
            zorder=4,
            label="净收益 Δ",
        )
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.095),
            ncol=3,
            frameon=False,
            fontsize=10,
        )
    fig.text(
        0.04,
        0.029,
        "单位为折算度。改选贡献按全部评分格加权，未改选格贡献为零。11 日只有一个起点。",
        color="#48647a",
        fontsize=10,
    )
    return fig


if __name__ == "__main__":
    plot().savefig(OUT / "gains.png", dpi=180)
