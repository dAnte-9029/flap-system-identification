import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 11})
scores = pd.read_csv("summary.csv")
pairs = pd.read_csv("pairs.csv")
fig, axes = plt.subplots(2, 2, figsize=(12, 7.7), gridspec_kw={"width_ratios": [1, 1.15]})
dark = "#193552"
teal = "#007869"
orange = "#b54b13"
for i, a in enumerate("pq"):
    left, right = axes[i]
    sub = scores[scores.axis == a]
    left.set_ylim(5.6, -0.6)
    left.set_xlim(0, sub.mse.max() * 1.22)
    left.set_yticks(range(6), sub.group)
    left.set_ylabel(["p  滚转", "q  俯仰"][i], fontsize=13, labelpad=10)
    for j, r in enumerate(sub.itertuples()):
        col = teal if r.group in ["K", "Z"] else dark
        left.barh(
            j, r.mse, height=0.53, color=col, alpha=1 if r.group in ["WD", "F", "Z", "K"] else 0.6
        )
        left.text(r.mse + sub.mse.max() * 0.022, j, f"{r.mse:.5f}", va="center", color=col)
    right.set_ylim(2.55, -0.55)
    right.set_yticks(range(3), ["C − Z", "K − Z", "Z − F"])
    right.axvline(0, color="#667887", lw=1, ls="--")
    right.set_xlim([(-0.0055, 0.022), (-0.0033, 0.013)][i])
    for j, r in enumerate(pairs[pairs.axis == a].iloc[:3].itertuples()):
        col = dict(right=teal, left=orange, uncertain=dark)[r.stable]
        right.plot([r.lo, r.hi], [j, j], color=col, lw=2.5, marker="|", ms=10)
        right.plot(r.mean, j, "o", color=col, ms=8)
        right.text(
            r.mean, j - 0.19, f"{r.mean:+.5f}", ha="center", color=col, va="bottom", fontsize=10
        )
    for ax in [left, right]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dde5ed", lw=0.8)
        ax.tick_params(axis="x", labelsize=9)
fig.subplots_adjust(top=0.79, bottom=0.115, left=0.085, right=0.975, wspace=0.19, hspace=0.22)
fig.text(0.086, 0.923, "跨日留出预测   /   120–200 ms 机体角速度", fontsize=19, weight="bold", color=dark)
fig.text(0.086, 0.873, "12 日  ·  73 架  ·  4,082 窗      每个点为配对均值，横线为整日重抽的 95% 描述区间。", fontsize=12)
for ax, title in zip(axes[0], ["宏 MSE   ·   越小越好", "配对 MSE 差   ·   正值有利于右侧方法"]):
    ax.set_title(title, loc="left", fontsize=13, pad=12, color=dark)
fig.text(0.087, 0.035, "单位均为 (rad/s)²。左右图及两轴刻度不同。K 和 Z 均含 WD 与公共特征修正。", fontsize=11, color=dark)
fig.savefig("transfer.png", dpi=135)
