import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
import numpy as np

plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 11})
scores = pd.read_csv("forecasts.csv").set_index(["axis", "arm"]).mse
bounds = pd.read_csv("oracle.csv").set_index(["axis", "space"]).L
fig, axes = plt.subplots(2, 2, figsize=(12, 7.9), sharex="row")
blue, teal, gold = "#34597a", "#007564", "#ac520d"
for i, axis in enumerate("pq"):
    for j, ax in enumerate(axes[i]):
        forecast = j == 0
        names = ["T", "S", "M", "K", "WD", "F"] if forecast else ["mix", "K", "C", "Z", "all"]
        labels = names if forecast else ["A_" + k for k in names]
        top = 0.295 if i == 0 else 0.122
        color = blue if forecast else gold
        ax.set_facecolor("#f4f8fc" if forecast else "#fff7ec")
        ax.set_xlim(0, top)
        ax.set_ylim(len(names) - 0.45, -0.65)
        ax.set_yticks(range(len(names)), labels)
        for k, style, c in [("WD", ":", blue), ("F", "--", teal)]:
            ax.axvline(scores[axis, k], color=c, ls=style, lw=1.5)
        for y, k in enumerate(names):
            value = (scores if forecast else bounds)[axis, k]
            col = teal if k == "F" else color
            ax.hlines(y, 0, value, color=col, alpha=0.37, lw=3)
            ax.plot(value, y, "o" if forecast else "D", color=col, ms=7)
            ax.text(
                value + 0.019 * top,
                y,
                f"{value:.4f}",
                va="center",
                fontsize=10,
                color=col,
                bbox=dict(facecolor=ax.get_facecolor(), edgecolor="none", pad=0.4),
            )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.grid(axis="x", alpha=0.16)
        if forecast:
            ax.set_ylabel(["p   滚转", "q   俯仰"][i], fontsize=13, labelpad=14)
        if i == 0:
            ax.set_title(
                ["真实预测   ·   评分标签仅用于计分", "事后下界   ·   使用评分标签，不是泛化成绩"][j],
                loc="left",
                color=color,
                fontsize=14,
                pad=15,
            )
fig.subplots_adjust(left=0.09, right=0.975, top=0.79, bottom=0.14, wspace=0.20, hspace=0.25)
fig.text(0.09, 0.925, "120–200 ms 角速度误差   /   12 日、73 架、4,082 窗", fontsize=19, weight="bold")
fig.text(0.09, 0.878, "每行左右共用刻度，越低越好。右图为每折、每种子、每轴共享线性修正的样本内最小 MSE。", fontsize=12)
fig.text(0.09, 0.048, "宏 MSE  (rad/s)²", fontsize=12)
fig.text(0.39, 0.048, "蓝色点线   WD 归档预测", color=blue, fontsize=12)
fig.text(0.70, 0.048, "绿色虚线   F 归档预测", color=teal, fontsize=12)
fig.savefig("comparison.png", dpi=150)
