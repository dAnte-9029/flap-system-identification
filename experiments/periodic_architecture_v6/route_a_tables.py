"""Render the prespecified contrasts from completed frozen results; no inference or model selection."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TEST = HERE / "results/historical_holdout"
DEV = HERE.parent / "periodic_architecture_v5/results/validation"
POPS = [(DEV, "all", "开发验证"), (TEST, "all", "留出合并"),
        (TEST, "2026-09-08", "9 月 8 日"), (TEST, "2026-09-19", "9 月 19 日")]
SEEDS = ["seed_17", "seed_29", "seed_43"]
FLAGS = {"supported_direction": "支持", "opposite_direction": "反向",
         "inconclusive": "未定", "insufficient_flights": "架次不足"}
MODELS = ["mlp", "gru", "lstm", "tcn", "transformer"]


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
                      *["| " + " | ".join(map(str, row)) + " |" for row in rows]])


def estimate(row):
    return f"{row.value:+.4f} [{row.lo:+.4f}, {row.hi:+.4f}]"


def claim_label(row):
    if row.rq == "RQ1":
        architecture = "Transformer" if row.model == "transformer" else row.model.upper()
        return f"{architecture} · 直接 AVG 的慢角速度收益"
    if row.rq == "RQ2":
        label = {"gain": "短监督 RAW 历史收益", "horizon_interaction": "2 s 减 0.5 s 收益变化",
                 "three_way_interaction": "两架构收益变化之差"}[row.kind]
    else:
        metric = {"vD": "慢 vD", "velocity": "速度向量", "rate": "角速度向量",
                  "relative_score": "六轴综合分"}[row.metric]
        label = ("2 s 减 0.5 s 残余收益变化" if row.kind == "horizon_interaction"
                 else f"长监督残余收益（{metric}）")
    return row.model.upper().replace("_MINUS_", " − ") + " · " + label


def make_figure(primary):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), sharey=True, layout="constrained")
    styles = [("Development", "#484C52", "s"), ("Held-out (pooled)", "#10457A", "o"),
              ("Sep 8", "#CE6823", "^"), ("Sep 19", "#208474", "D")]
    for ax, model in zip(axes, ["gru", "tcn"]):
        for i, (_, _, label) in enumerate(POPS):
            data = primary[label].query("rq=='RQ2' and kind=='gain' and model==@model").sort_values("train_steps")
            x = np.arange(len(data)) + (i - 1.5) * .10
            tag, color, marker = styles[i]
            ax.plot(x, data.value, color=color, marker=marker, markersize=4.5, lw=1, label=tag)
            ax.vlines(x, data.lo, data.hi, color=color, lw=1.3)
            for bound in (data.lo, data.hi):
                ax.hlines(bound, x-.022, x+.022, color=color, lw=1.3)
        ax.axhline(0, color="#444", linestyle="--", lw=.75)
        ax.set(xticks=[0,1,2], xticklabels=["0.5","1","2"], xlabel="Training horizon (s)", title=model.upper())
        ax.grid(axis="y", color="#ddd", lw=.5)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("RAW-history gain in 2 s slow vD RMSE (m/s)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(TEST / "rq2_history_gain.png", dpi=200)
    plt.close(fig)


def main():
    if json.loads((TEST / "completion.json").read_text())["status"] != "complete":
        raise ValueError("a completed route A run is required")
    claims, primary, stats = {}, {}, {}
    for folder, day, label in POPS:
        for storage, file in [(claims,"claims.csv"), (primary,"primary.csv")]:
            frame = pd.read_csv(folder / file)
            storage[label] = frame[frame.stratum == day].copy()
        for family in ["C","D"]:
            stats[label, family] = pd.read_parquet(folder / family / f"statistics_{day}.parquet")
    out = ["# 路线 A · 冻结比较的数值附表",
           "下列收益为参照路径误差减实验路径误差。角速度单位为 rad/s，速度单位为 m/s，综合分无量纲。误差与区间保留四位小数，判定使用未舍入值。三个数字的种子顺序固定为 17、29、43。"]
    for rq in ["RQ1","RQ2","RQ3"]:
        out.append(f"## {rq} 的预登记方向")
        rows = []
        for _, definition in claims["开发验证"].query("rq==@rq").iterrows():
            vals = [frame[frame.claim==definition.claim].iloc[0] for frame in claims.values()]
            cells = [estimate(v) + " " + FLAGS[v.assessment] for v in vals]
            seeds = " / ".join(f"{vals[1][s]:+.4f}" for s in SEEDS)
            rows.append([claim_label(definition), "+" if definition.expected_sign==1 else "−", *cells, seeds])
        out.append(table(["比较","预期符号",*claims,"留出三种子"], rows))
    out.extend(["## RQ2 和 RQ3 的绝对慢 vD 误差",
                "每行在同一 2 s 全窗慢目标上评分。C1→AVG 的 RAW 监督读出、C2 的 RAW 历史和 C3 的 AVG 历史共用一组评价窗。D1 为零附加通道，D2 为残余通道。"])
    rows = []
    for label in primary:
        rmse = {}
        for family in ("C", "D"):
            frame = stats[label, family].query(
                "kind=='rmse' and variant=='moving' and scope=='full' and horizon==2 and metric=='vD'"
            )
            rmse[family] = frame.set_index(["name", "model", "train_steps"]).value
        hold = f"{rmse['C'].at[('slow_hold', 'persistence', 0)]:.4f}"
        for model in ("gru", "tcn"):
            for n in (25, 50, 100):
                c = [f"{rmse['C'].at[(path, model, n)]:.4f}" for path in ("C1_avg", "C2", "C3")]
                d = [f"{rmse['D'].at[(path, model, n)]:.4f}" for path in ("D1", "D2")] if n != 50 else ["—", "—"]
                rows.append([label, model.upper(), n / 50, *c, *d, hold])
    out.append(table(["队列","网络","监督/s","C1→AVG","C2","C3","D1","D2","慢持续值"], rows))
    out.extend(["## RQ1 的平均读出敏感性",
                "0.5 s 监督、0.5 s 全窗慢角速度向量。每格为直接 AVG 相对 RAW→AVG 的收益和 95% 区间。各算子依各自的原生支持评分。"])
    rows = []
    for label in primary:
        s = stats[label,"C"].query("name=='direct_AVG_gain' and kind=='gain' and train_steps==25 and scope=='full' and horizon==0.5 and metric=='rate'").set_index(["model","variant"])
        for m in MODELS:
            rows.append([label,m.upper(),*[estimate(s.loc[m,v]) if (m,v) in s.index else "无支持"
                                          for v in ["moving","post_only","known_period","known_readout"]]])
    out.append(table(["队列","网络","移动拍长","去真实前缀","起点拍长（目标与读出）","仅固定读出"],rows))
    out.extend(["## RQ3 的最后一秒角速度向量",
        "评价时段为 (1, 2] s。D1 与 D2 的绝对误差和配对收益均为 rad/s。"])
    rows = []
    for label in primary:
        s = stats[label,"D"].query("variant=='moving' and scope=='interval' and start==1 and horizon==2 and metric=='rate'").set_index(["model","train_steps","name","kind"])
        for m in ["gru","tcn"]:
            for n in [25,100]:
                gain = s.loc[(m,n,"residual_gain","gain")]
                rows.append([label,m.upper(),n/50,*[f"{s.loc[(m,n,p,'rmse')].value:.4f}" for p in ["D1","D2"]],
                             estimate(gain)," / ".join(f"{gain[k]:+.4f}" for k in SEEDS)])
    out.append(table(["队列","网络","监督/s","D1","D2","D2 收益 [95% 区间]","三种子"],rows))
    out.extend(["## 六轴、持续值基线与原生支持",
        "C 表包含 C1-RAW、C1→AVG、C2、C3 和持续值，D 表包含 D1、D2 及慢持续值。kind 为 rmse 的行给出绝对误差，gain_vs_hold 给出相对持续值的收益。scope 为 full、endpoint、interval 的行覆盖 0.2、0.5、1、2 s，另存 TCN 缓存边界。每个口径保留 vN、vE、vD、p、q、r、速度向量、角速度向量及六轴综合分。"])
    for family in ("C","D"):
        out.append(f"[{family} 合并统计]({family}/statistics_all.parquet) · [{family} 9 月 8 日]({family}/statistics_2026-09-08.parquet) · [{family} 9 月 19 日]({family}/statistics_2026-09-19.parquet) · [逐架 MSE]({family}/flight_mse.parquet) · [逐架原生支持]({family}/support.csv)")
    (TEST / "tables_zh.md").write_text("\n\n".join(out)+"\n")
    make_figure(primary)

if __name__ == "__main__":
    main()
