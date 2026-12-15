"""Produce both E24 figures from aggregate tables only."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

out = Path(__file__).with_name("diagnostics_e24")
font = font_manager.FontProperties(
    fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
)
plt.rcParams.update(
    {
        "font.family": font.get_name(),
        "axes.unicode_minus": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#c7d2d9",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "font.size": 11,
        "text.color": "#18324A",
        "axes.labelcolor": "#18324A",
        "xtick.color": "#324d60",
        "ytick.color": "#324d60",
    }
)
colors = dict(G="#8896A5", N="#254A78", P="#008579", D="#CE572B")


def panels(title):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), layout="constrained")
    fig.suptitle(title, fontsize=17, fontweight="bold")
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5ebef")
        ax.tick_params(length=0, pad=6)
    return fig, axes


def facts():
    r = pd.read_csv(out / "rmse.csv")
    r = r[r["mode"] == 0].set_index(["group", "kind"])
    fig, axes = panels("E24   |   实录参考下的留日期预测")
    for ax, key, title in zip(
        axes[0], ["roll", "yaw2"], ["全程滚转 RMSE（度）", "两秒相对航向 RMSE（度）"]
    ):
        for i, k in enumerate(colors):
            ax.bar(
                np.arange(4) + (i - 1.5) * 0.2,
                [r.loc[(g, k + "F"), key] for g in ["mid", "main", "hold", "deviate"]],
                0.18,
                label=k,
                color=colors[k],
            )
        ax.set_xticks(range(4), ["全部 414", "主集 251", "保持 82", "偏离 169"])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
        ax.legend(ncol=4, frameon=False, loc="upper right")
        ax.set_title(title)
    p = pd.read_csv(out / "pairs.csv", na_values="不可估")
    j = p[(p["group"] == "main") & (p["mode"] == 0) & (p.pair == "PF-DF")].iloc[0]
    days = [6, 11, 12, 13, 15, 16, 18]
    v = [j["d" + str(d)] for d in days]
    ax = axes[1, 0]
    ax.bar(range(7), v, color=[colors["D" if y > 0 else "P"] for y in v], width=0.65)
    ax.axhline(0, color="#526879", lw=0.9)
    ax.set_xticks(range(7), [str(d) + "日" for d in days])
    ax.set_title("主集逐日 J（度²）    正值有利于 D，负值有利于 P")
    for i, y in enumerate(v):
        ax.text(
            i,
            y + np.sign(y) * 0.22,
            f"{y:+.2f}",
            ha="center",
            va="bottom" if y > 0 else "top",
            fontsize=10,
        )
    ax.set_ylim(-5.5, 5.8)
    ax = axes[1, 1]
    ax.set_title("主集两秒航向 RMSE（度）    三种子合并后开方")
    for i, k in enumerate(colors):
        y = r.loc[("main", k + "F"), "yaw2"]
        ax.barh(3 - i, y, color=colors[k], height=0.58)
        ax.text(y + 0.2, 3 - i, f"{y:.3f}", va="center")
    ax.set_yticks(range(4), list(colors)[::-1])
    ax.set_xlim(0, 14.5)
    fig.savefig(out / "facts.png", dpi=170)


def response():
    r = pd.read_csv(out / "response.csv")
    fig, axes = panels("E24   |   同一起点的有向响应差    ·    S = 157")
    for col, (pair, title) in enumerate([("BA", "晚收减早收"), ("HB", "保持减晚收")]):
        for row, (key, label) in enumerate([("roll", "滚转"), ("yaw", "航向")]):
            ax = axes[row, col]
            for m, color in colors.items():
                g = r[(r.day == 0) & (r.pair == pair) & (r.model == m)].groupby("step")[
                    key
                ]
                t = g.mean().index * 0.2
                if m in "PD":
                    ax.fill_between(
                        t,
                        g.min().to_numpy(),
                        g.max().to_numpy(),
                        color=color,
                        alpha=0.17,
                    )
                ax.plot(
                    t,
                    g.mean(),
                    color=color,
                    label="P = D" if row == 0 and m == "P" else m,
                    lw=2,
                    marker="o",
                    ms=3,
                )
                if row == 0 and m == "P":
                    break
            ax.set_title(f"{title}   /   {label}差（度）")
            ax.set_xticks([0.2, 0.6, 1, 1.4, 1.8, 2])
            ax.set_xlabel("预测时间（秒）")
            ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.savefig(out / "response.png", dpi=170)


if __name__ == "__main__":
    facts()
    response()
