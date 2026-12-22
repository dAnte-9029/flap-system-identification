import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 11})
s = pd.read_csv("summary.csv")
d = pd.read_csv("daily.csv")
fig, axes = plt.subplots(2, 3, figsize=(12, 7.8), sharey=True, sharex="row")
for row, axis in enumerate("pq"):
    for col, (metric, label) in enumerate(
        zip("GMR", ["T − S   典型波形", "X − S   同日异架", "L − S   同架较早"])
    ):
        group = "TSXL" if col == 2 else "TSX"
        ax = axes[row, col]
        ax.axvline(0, color="#455464", lw=1)
        ax.axhspan(-0.55, 0.55, color="#edf2f7")
        for part, color, offset, txt in [
            ("total", "#12538b", 0.14, "总误差"),
            ("sync", "#c24e13", -0.14, "同步分量"),
        ]:
            query = "group==@group and part==@part and metric==@metric and axis==@axis"
            a = s.query(query).iloc[0]
            b = d.query(query).sort_values("date", ascending=False)
            ax.scatter(b.value, np.arange(1, 13) + offset, color=color, s=23, label=txt)
            ax.plot([a.lo, a.hi], [offset] * 2, color=color, lw=2)
            ax.scatter(a["mean"], offset, color=color, marker="D", s=34)
        ax.set_yticks(range(13), ["宏平均"] + b.date.str[-2:].tolist())
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.65, 12.6)
        ax.tick_params(axis="x", labelsize=9)
        if col == 0:
            ax.set_ylabel(axis + "  ·  9 月日期", fontsize=12)
        if row == 0:
            ax.set_title(label, fontsize=13, pad=10)
fig.subplots_adjust(left=0.09, right=0.98, top=0.85, bottom=0.11, hspace=0.23, wspace=0.12)
fig.text(0.09, 0.945, "首拍角速度误差差值", fontsize=18, weight="bold")
fig.text(0.09, 0.903, "正值表示本窗历史 S 更好。前两列用 3,876 窗，末列用 2,699 窗。菱形与横线为宏平均和整日重抽 95% 区间。", fontsize=11)
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="upper right",
    bbox_to_anchor=(0.98, 0.982),
    ncol=2,
    frameon=False
)
fig.supxlabel("对照 − 本窗历史    MSE 差  (rad/s)²", y=0.025, fontsize=12)
fig.savefig("first.png", dpi=155)
