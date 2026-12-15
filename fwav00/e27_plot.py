"""Daily contrasts under the same held-out P endpoints."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
import numpy as np

OUT = Path(__file__).with_name("diagnostics_e27")


def plot():
    font = font_manager.FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    plt.rcParams.update(
        {
            "font.family": font.get_name(),
            "axes.unicode_minus": False,
            "font.size": 11,
            "text.color": "#163650",
            "xtick.color": "#354f63",
            "ytick.color": "#354f63",
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bfcdd6",
        }
    )
    g = pd.read_csv(OUT / "contrasts.csv").query("by == 'day'")
    n = pd.read_csv(OUT / "coverage.csv").starts
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.965, wspace=0.13, bottom=0.19, top=0.76)
    fig.text(0.043, 0.91, "E27   |   观测配对有价值，但稳健反馈没有降低等日损失", fontsize=17, weight="bold")
    fig.text(
        0.043,
        0.837,
        "跨模型评价   /   147 个起点，三个 P 种子   /   正值表示 R1 额外损失更低，括号内为起点数",
        color="#496376",
    )
    labels = [f"{d}日  ({m})" for d, m in zip(g.key, n)] + ["七天等权"]
    for ax, key, title in zip(
        axes, ["delta", "I"], ["开环减反馈    Δ = R0 − R1", "组内置换减实际配对    I = mix − R1"]
    ):
        ax.set_title(title, loc="left", pad=11, fontsize=13)
        ax.set_xlim(-0.49, 0.57)
        ax.set_ylim(-0.65, 7.65)
        ax.set_yticks(np.arange(8), labels[::-1])
        ax.set_xticks(np.arange(-0.4, 0.5, 0.2))
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e0e7ec")
        ax.axhspan(-0.55, 0.55, color="#edf2f6")
        ax.axvline(0, color="#738797", lw=1)
        ax.set_xlabel("折算度", labelpad=7)
        for i, v in enumerate([*g[key], g[key].mean()]):
            ax.barh(7 - i, v, height=0.51, color="#057c76" if v >= 0 else "#c3532b")
            ax.text(
                v + (0.015 if v >= 0 else -0.015),
                7 - i,
                f"{v:+.3f}" if v else "0.000",
                ha="left" if v >= 0 else "right",
                va="center",
                weight="bold" if i == 7 else "normal",
                fontsize=10,
            )
    fig.text(
        0.043, 0.037, "11 日仅一个起点，置换后观测不变。两图使用相同坐标范围。", fontsize=10, color="#496376"
    )
    return fig


if __name__ == "__main__":
    plot().savefig(OUT / "feedback.png", dpi=180)
