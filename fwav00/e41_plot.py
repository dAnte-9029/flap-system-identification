"""Daily stronger-reference gains and changes against the global reference."""
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import pandas as pd
import numpy as np
from e41_replay import OUT


def main():
    font = font_manager.FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    s = pd.read_csv(OUT / "summary.csv").set_index("stream").loc["offset"]
    daily = pd.read_csv(OUT / "daily.csv").query("stream=='offset'").set_index("day")
    data = pd.concat([daily, s.to_frame().T], ignore_index=True)
    best = s.best
    y = np.arange(8)
    ink, green, red = "#16354b", "#00796f", "#bc512f"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.9))
    fig.subplots_adjust(left=0.095, right=0.977, wspace=0.19, top=0.765, bottom=0.175)
    fig.text(
        0.035,
        0.903,
        "E41   |   直接优化达标率，七日中仅一天超过较强参照",
        fontproperties=font,
        fontsize=18,
        color=ink,
    )
    fig.text(
        0.035,
        0.847,
        "P offset，单位为百分点。左图各日重新选较强参照，右图始终对比全体较强参照。",
        fontproperties=font,
        color=ink,
    )
    for ax, title in [(left, "D 相对 B、Z 中较强者的收益 G"), (right, f"D 相对 {best} 的改对与改错贡献")]:
        ax.axhspan(6.5, 7.5, color="#ebf2f5")
        ax.axvline(0, color=ink, lw=0.8)
        ax.grid(axis="x", color="#dee7ea")
        ax.set_axisbelow(True)
        ax.set_ylim(7.5, -0.55)
        ax.spines[:].set_visible(False)
        ax.set_title(
            title, loc="left", pad=12, fontproperties=font, fontsize=12, color=ink
        )
        ax.tick_params(length=0, colors=ink)
    left.set_yticks(
        y,
        [f"{d} 日   {v.best}" for d, v in daily.iterrows()] + [f"全体   {best}"],
        fontproperties=font,
    )
    right.set_yticks(y, [f"{d} 日" for d in daily.index] + ["全体"], fontproperties=font)
    left.set_xlim(-4.7, 3.5)
    left.axvline(1, ls="--", lw=1, color="#798e97")
    right.set_xlim(-6.1, 3.7)
    for ax, values in [
        (left, data.G),
        (right, data["gain_" + best]),
        (right, -data["loss_" + best]),
    ]:
        for j, v in enumerate(values.astype(float) * 100):
            if v == 0:
                continue
            color = green if v > 0 else red
            ax.barh(j, v, 0.53, color=color)
            ax.text(
                v + np.sign(v) * 0.10,
                j,
                f"{v:+.3f}",
                ha="left" if v > 0 else "right",
                va="center",
                color=color,
                fontsize=9,
            )
    fig.text(
        0.06, 0.063, "虚线为全体收益门槛 +1 点。全体按日期等权后选择参照。", fontproperties=font, color=ink
    )
    fig.text(0.56, 0.063, "负值为成功转失败，正值为失败转成功。", fontproperties=font, color=ink)
    fig.savefig(OUT / "comparison.png", dpi=190)


if __name__ == "__main__":
    main()
