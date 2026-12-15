"""Compare the same six hypotheses and worst cases under both residual scales."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import pandas as pd

out = Path(__file__).with_name("diagnostics_e25")
font = font_manager.FontProperties(
    fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
)
plt.rcParams.update(
    {
        "font.family": font.get_name(),
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#cbd6df",
        "text.color": "#17324d",
        "xtick.color": "#405569",
        "ytick.color": "#17324d",
    }
)


def plot():
    data = pd.read_csv(out / "scenarios.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.76, bottom=0.16, wspace=0.11)
    fig.text(0.055, 0.925, "B−A  |  十格航向增量提高辨别率，最弱情景仍低于门槛", fontsize=17, weight="bold")
    fig.text(
        0.055,
        0.86,
        "12 对 · 6 天 · 每项 4,096 种等概率分配      行标签为响应假设与保留的 P 种子",
        color="#405569",
    )
    for ax, scale, limit in zip(axes, [1, 1.5], [0.8, 0.7]):
        r = data[(data.group == "main") & (data.scale == scale)]
        p = r.pivot(
            index=["held", "truth"], columns="readout", values="rate"
        ).sort_index()
        labels = [f"{m}   /   {s}" for s, m in p.index] + ["最弱 W"]
        ax.set_title(
            "原误差   λ = 1" if scale == 1 else "压力情景   λ = 1.5", loc="left", pad=10
        )
        ax.set_xlim(0.455, 0.86)
        ax.set_ylim(-0.6, 6.65)
        ax.set_yticks(range(7), labels[::-1])
        ax.set_xticks([0.5, 0.6, 0.7, 0.8])
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="x", color="#dce5eb", lw=0.8)
        ax.tick_params(length=0, pad=7)
        ax.axhspan(-0.55, 0.55, color="#e9f4f4")
        ax.axvline(limit, color="#b24b27", ls="--", lw=1.3)
        ax.text(limit + 0.004, 6.34, f"{limit:.0%} 门槛", color="#a34624", fontsize=9)
        for j, (e, t) in enumerate(
            zip([*p.endpoint, p.endpoint.min()], [*p.time, p.time.min()])
        ):
            y = 6 - j
            ax.plot([e, t], [y, y], color="#aec3d3", lw=2.5)
            for v, color, marker, dx, ha, name in [
                (e, "#38568b", "o", -0.008, "right", "两秒终点"),
                (t, "#007d73", "D", 0.009, "left", "十格增量"),
            ]:
                ax.scatter(
                    v,
                    y,
                    s=46,
                    c=color,
                    marker=marker,
                    zorder=3,
                    label=name if not j else None,
                )
                ax.text(
                    v + dx,
                    y,
                    f"{v*100:.2f}",
                    va="center",
                    ha=ha,
                    color=color,
                    fontsize=10,
                    bbox=dict(
                        facecolor="white" if y else "#e9f4f4", edgecolor="none", pad=0.8
                    ),
                    weight="bold" if not y else "normal",
                )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    return fig


if __name__ == "__main__":
    plot().savefig(out / "discrimination.png", dpi=180)
