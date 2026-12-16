"""Plot the two value decompositions using only published aggregates."""
import json
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd
from e35_lock import OUT


def main():
    cn = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    blue, teal, ink = "#325b85", "#008478", "#17334b"
    result = json.loads((OUT / "summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.20, top=0.735, wspace=0.16)

    def text(x, y, label, size=11, color=ink):
        fig.text(x, y, label, fontproperties=cn, fontsize=size, color=color)

    text(0.04, 0.91, "E35    已知评分模型与预知偏移，分别多保留多少共同前段机会？", 17)
    text(0.04, 0.825, "■  用 P 替代 N 配对", 12, blue)
    text(0.245, 0.825, "■  已知 P 后再预知偏移", 12, teal)
    text(0.665, 0.825, "单位为百分点，均值按七日等权", 11)
    for ax, (file, title, k, l) in zip(
        axes, [("daily", "规定随机环境", "M", "I"), ("observed", "原记录共同偏移", "M_obs", "I_obs")]
    ):
        df = pd.read_csv(OUT / (file + ".csv"))
        ax.set_title(
            title, fontproperties=cn, fontsize=13, color=ink, loc="left", pad=7
        )
        ax.axvspan(6.55, 7.48, color="#e7f0f3")
        ax.axhline(0, color="#647789", lw=0.8)
        for name, dx, color in [(k, -0.185, blue), (l, 0.185, teal)]:
            val = np.r_[df[name], result[name]] * 100
            x = np.arange(8) + dx
            ax.bar(x, val, width=0.345, color=color)
            for pos, v in zip(x, val):
                if v > 0:
                    ax.text(
                        pos, v + 0.23, f"{v:.2f}", ha="center", color=color, fontsize=8
                    )
        ax.text(1, 0.24, "0", color=ink, ha="center")
        ax.set_xticks(
            range(8), [str(d) + "日" for d in df.day] + ["均值"], fontproperties=cn
        )
        ax.set(xlim=(-0.55, 7.55), ylim=(0, 13.7), yticks=range(0, 14, 2))
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dee6ec")
        ax.tick_params(colors=ink, length=0, pad=6)
    text(0.04, 0.081, "11 日仅一个起点，配对固定。原记录的偏移价值还可能包含校准分布失配和工况相关性。", 10)
    fig.savefig(OUT / "values.png", dpi=190)


if __name__ == "__main__":
    main()
