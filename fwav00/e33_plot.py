"""Render aggregate results only."""
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import pandas as pd
from e33_replay import OUT


def main():
    cn = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    main = pd.read_csv(OUT / "summary.csv").iloc[0]
    pair, mid = pd.read_csv(OUT / "planners.csv").iloc[:2].itertuples(index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    fig.subplots_adjust(left=0.16, right=0.985, top=0.79, bottom=0.19, wspace=0.54)
    fig.text(
        0.025,
        0.91,
        "E33    两个同向目标相隔 8°，共同前段能保留多少选择？",
        fontproperties=cn,
        size=17,
        color="#132d43",
    )
    fig.text(
        0.025,
        0.035,
        "共同偏移评分   /   七日等权   /   左图四类互斥，右图 Q 允许事后选后缀，双命中使用起点预选的两条路径",
        fontproperties=cn,
        size=10,
        color="#516576",
    )
    groups = [
        (
            "按最晚揭晓时刻分解",
            ["至少一侧无解", "须更早分开", "只能等到 0.4 s", "能等到 1.0 s"],
            [main.unreachable, main.early, main.main_only, main.Z],
            ["#8d9dad", "#cb783b", "#20867d", "#254962"],
            100,
            20,
        ),
        (
            "主时序下的机会与双命中",
            ["固定前段 B", "随起点选 U", "Pair  Q", "Pair  双命中", "Mid  Q", "Mid  双命中"],
            [main.B, main.U, pair.Q, pair.P_hit, mid.Q, mid.P_hit],
            ["#8d9dad", "#254962", "#66b9b1", "#16756e", "#f0ab72", "#bd6229"],
            16,
            4,
        ),
    ]
    for ax, (title, labels, values, colors, limit, step) in zip(axes, groups):
        ax.set_title(title, fontproperties=cn, size=13, loc="left", pad=12)
        for i, (v, c) in enumerate(zip(values, colors)):
            ax.barh(i, v * 100, height=0.57, color=c)
            ax.text(
                v * 100 + limit * 0.015,
                i,
                f"{v:.3%}" if v < 0.001 else f"{v:.2%}",
                va="center",
                size=10,
                color="#132d43",
            )
        ax.set_yticks(range(len(labels)), labels, fontproperties=cn)
        ax.invert_yaxis()
        ax.set_xlim(0, limit * 1.06)
        ax.set_xticks(
            range(0, limit + 1, step), [str(t) + "%" for t in range(0, limit + 1, step)]
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#354e62")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e7eb")
    fig.savefig(OUT / "opportunity.png", dpi=190)


if __name__ == "__main__":
    main()
