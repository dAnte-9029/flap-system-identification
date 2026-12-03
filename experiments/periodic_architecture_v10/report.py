"""Write manuscript tables and the Chinese summary from the two frozen evaluations."""
import json
from pathlib import Path

import pandas as pd
from analyze import HERE, OUT, MODELS, PATHS, METRICS, latex_table

POPS=["development","historical_holdout"]
LABEL={"C1_raw":"C1 RAW","C1_avg":"C1→AVG","C2":"C2","C3":"C3"}
def estimate(r):
    return f"{r.value:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]"

def mdtable(cols,rows):
    return "\n".join(["| "+" | ".join(cols)+" |","|"+"---|"*len(cols)]+["| "+" | ".join(map(str,row))+" |" for row in rows])

def main():
    reports=[]
    for pop in POPS:
        stats=pd.read_parquet(OUT/pop/"paired_statistics.parquet")
        perf=pd.read_csv(OUT/pop/"performance_and_ranks.csv")
        base=stats.query("scope=='full' and horizon==2 and metric=='relative_score'")
        title="开发验证" if pop=="development" else "历史留出补充评价"
        lines=[f"## {title}","### H1 与 H4 · 同一 2 s 预测窗内的相邻训练时域收益",
            "每格为较短监督的综合分减较长监督的综合分。正值表示延长训练时域改善预测。最后一列为前段收益减后段收益，区间由同次配对重抽直接得到。"]
        rows=[]
        for m in MODELS:
            for p in PATHS:
                group=base.query("model==@m and path==@p")
                gains=group.query("kind=='gain'").sort_values("steps")
                early=group.query("kind=='early_minus_late_gain'").iloc[0]
                rows.append([m.upper(),LABEL[p],estimate(gains.iloc[0]),estimate(gains.iloc[1]),estimate(early)])
        lines.append(mdtable(["架构","读出","0.5→1 s","1→2 s","前段收益 − 后段收益（95% CI）"],rows))
        axes=stats.query("scope=='full' and horizon==2 and metric in ['vN','vE','vD','p','q','r'] and path in ['C1_raw','C2','C3']")
        axisrows=[]
        for m in MODELS:
            first=axes.query("model==@m and kind=='gain' and steps==50").set_index(["metric","path"]).sort_index()
            second=axes.query("model==@m and kind=='gain' and steps==100").set_index(["metric","path"]).sort_index()
            diff=axes.query("model==@m and kind=='early_minus_late_gain'").set_index(["metric","path"]).sort_index()
            assert len(first)==18
            axisrows.append([m.upper(),int(((first.value>0)&(diff.value>0)).sum()),
                        int(((first.lo>0)&(diff.lo>0)).sum()),int((second.value<0).sum()),int((second.hi<0).sum())])
        lines.append("逐轴检查使用三个配置各自的直接目标，每架构共 18 项。计数为相关指标的描述性汇总。Phase IX 的自主减局部误差同时涉及真值注入；此处的前后段检验只针对实际自主预测。")
        lines.append(mdtable(["架构","前段正收益且大于后段","前段收益和前减后区间均为正","后段恶化点估计","后段恶化区间排除零"],axisrows))
        lines.append("### H2 · 架构排名")
        ranks=perf.query("horizon==2 and metric=='relative_score'")
        ordered=[]
        for p in PATHS:
            row=[LABEL[p]]
            for k in (25,50,100):
                g=ranks.query("path==@p and steps==@k").sort_values("rank")
                row.append("、".join(f"{r.model.upper()} ({r.value:.3f})" for r in g.itertuples()))
            ordered.append(row)
        lines.append(mdtable(["读出","0.5 s 监督","1 s 监督","2 s 监督"],ordered))
        lines.append("按点估计由低到高排列。完整的同航次架构差区间见 paired_statistics.parquet 中的 architecture_gap。")
        lines.append("### H3 · 共同 AVG 目标下的配置差")
        rows=[]
        for m in MODELS:
            for p in ("C1_avg","C2"):
                g=base.query("model==@m and path==@p and kind=='configuration_gap'").sort_values("steps")
                d=base.query("model==@m and path==@p and kind=='gap_change'").sort_values("steps")
                rows.append([m.upper(),"C1→AVG − C2" if p=="C1_avg" else "C2 − C3",*[estimate(r) for r in g.itertuples()],*[estimate(r) for r in d.itertuples()]])
        lines.append(mdtable(["架构","前者减后者","0.5 s","1 s","2 s","差值变化 0.5→1","差值变化 1→2"],rows))
        lines.append("C1→AVG 与 C2 共享 RAW 历史，同时改变初始状态、训练目标和预测读出。C2 与 C3 共享 AVG 初值和目标，改变历史表示。正差有利于后者。")
        lines.append("### 训练时域内表现与误差出现的位置")
        lines.append("C2 作为共同 AVG 目标下的 RAW 历史预测路径，以下并列各自训练前缀的综合分，以及从 0.5 s 延至 1 s 监督后在互斥预测区间内的收益。前缀分数越低越好，区间收益为正表示改善。其他配置、种子和逐轴结果保留在同目录统计文件中。")
        interval=stats.query("kind=='gain' and steps==50 and scope=='interval' and path=='C2' and metric=='relative_score'")
        own=perf.query("path=='C2' and horizon==steps/50 and metric=='relative_score'")
        local=[]
        for m in MODELS:
            prefix=own.query("model==@m").sort_values("steps")
            slices=interval.query("model==@m").sort_values("horizon")
            local.append([m.upper(),*[f"{r.value:.4f}" for r in prefix.itertuples()],
                          *[estimate(r) for r in slices.itertuples()]])
        lines.append(mdtable(["架构","0.5/0.5 s","1/1 s","2/2 s","(0,0.2] s","(0.2,0.5] s","(0.5,1] s","(1,2] s"],local))
        reports.append("\n\n".join(lines))

        paper=HERE/"paper"/pop
        for kind in ("gain","early_minus_late_gain","configuration_gap","gap_change"):
            rows=[]
            for r in base.query("kind==@kind").sort_values(["model","path","steps"]).itertuples():
                rows.append([r.model.upper(),r.path,r.reference,f"{r.previous_steps/50:g}" if r.previous_steps else "--",f"{r.steps/50:g}",estimate(r)])
            latex_table(paper/f"{kind}.tex",f"{pop.replace('_',' ').title()}, {kind.replace('_',' ')} in normalized score at fixed 2 s. Paired flight 95\\% intervals.",
                        ["Model","Path","Reference","From (s)","To (s)","Estimate [95\\% CI]"],rows)
    paper=HERE/"paper"
    manuscript=[r"\documentclass{article}",r"\usepackage[a4paper,margin=15mm]{geometry}",
                r"\usepackage{graphicx}",r"\begin{document}"]
    for pop in POPS:
        figs=sorted((paper/pop).glob("*.pdf"))
        for f in figs:
            manuscript.extend([r"\noindent\includegraphics[width=\linewidth]{"+str(f.relative_to(paper))+"}",r"\clearpage"])
        for f in sorted((paper/pop).glob("*.tex")):
            manuscript.extend([r"\input{"+str(f.relative_to(paper))+"}",r"\clearpage"])
    (paper/"supplement.tex").write_text("\n".join(manuscript+[r"\end{document}"])+"\n")
    curve=[]
    for folder in sorted((OUT/"members").iterdir()):
        stage=json.loads((folder/"stage_144.json").read_text())
        curve.append(stage)
    check=pd.read_csv(OUT/"validation_selection_check.csv")
    head=f"""# Phase X · 五架构训练时域与原生观测预测误差

以 Phase IX 的 434378d 为起点。Phase VII 补齐了 MLP、LSTM、Transformer 的 2 s 监督，Phase VIII 冻结了模型和诊断，Phase IX 使用了 GRU、TCN 的 18 个既有 1 s 成员。本轮实际训练另外 27 个 1 s 成员。C1–C3 矩阵共 135 个独立权重，各读出中的 C1 RAW 与 C1→AVG 共享同一权重。

## 对论文主线的影响

**共同的 2 s 预测任务上，延长训练时域在两段都降低了综合分，改善出现在哪一段取决于架构和目标。** 五架构 × 四读出 × 两段共 40 个配对综合分收益，在开发和历史补充队列分别全部为正，逐项 95% 区间均在零以上。MLP、LSTM、GRU、TCN 在开发的四条读出上均以前段收益较大，前段减后段的配对区间均为正。Transformer 的 C1→AVG 则从后段获益更多，开发的前段减后段为 −0.2123 [−0.2882, −0.1416]，历史补充为 −0.1589 [−0.1955, −0.1238]。开发 Transformer C2 两段改善 0.5510、0.5853，其差的区间跨零。C3 则以前段为主。论文可以把前段收益集中的结论扩展到 MLP 和 LSTM 的综合分，Transformer 需要按目标和读出报告。

**1 s 监督补出了两端比较看不到的排名。** 开发 C2 和 C3 的综合分第一名随监督时域依次为 GRU、TCN、Transformer。Transformer 在 1 s 监督下两项仍居第五。2 s 监督时，开发 TCN 减 Transformer 的 C2 差为 +0.0023 [−0.0036, +0.0090]，C3 差为 +0.0048 [−0.0008, +0.0109]。历史留出两项均由 TCN 点估计领先，其中 C2 的差为 −0.0042 [−0.0076, −0.0008]。这限定了“长监督下 Transformer 追上领先组”这一表述的精度。C1 RAW 在两队列三个训练时域均由 TCN 领先。

**同一 AVG 目标上的表示结论随监督时域改变。** 开发 TCN 的 C1→AVG 减 C2 综合分从 −0.2595 变为 +0.0363、+0.0318，首段已经翻转，历史留出同向。MLP 的 C2 减 C3 则从 −0.0632 过渡到 +0.0003，再到 +0.0095；中间区间跨零，长监督下 AVG 历史的优势在两队列均可分辨。两种比较中发生改变的模型输入、初值和目标各不相同。正文应分别报告。

**综合分改善可以伴随部分轴或早期预测区间恶化。** 开发 LSTM C2 从 1 s 延至 2 s 后，q 轴 RMSE 增加 0.0101 [0.0076, 0.0127] rad/s，同一模型的六轴综合分仍改善。开发 MLP C2 从 0.5 s 延至 1 s 后，最初 0.2 s 的综合分恶化 0.0814，而最后 1 s 改善 0.2309。其各自训练前缀上的分数为 0.4937、0.5149、0.5082。正文比较架构应固定预测时域，另列训练前缀分数说明问题难度如何随预测时间改变。Phase IX 的真值注入和历史梯度证据仍限于已执行的模型与诊断；本轮对新增架构的推断限于自主预测表现。

[135 个权重身份](results/matrix_135.csv) · [开发性能与排名](results/development/performance_and_ranks.csv) · [历史补充性能与排名](results/historical_holdout/performance_and_ranks.csv) · [论文图表 PDF](paper/supplement.pdf) · [训练输入核对](results/training_inputs.csv) · [逐成员选模复算](results/validation_selection_check.csv) · [最终核查](results/release_checks.json)

### 数据、训练与估计量

训练数据 velocity_rate_multistep_v1 含 93 航次、10,383 窗，21 个历史节点跨 0.4 s，预测步长 20 ms。固定种子 17、29、43。AdamW，batch 256，每轮 41 次更新。前 48、49–80、81–112、113–144 轮的学习率依次为 0.001、0.0003、0.0001、0.00003。比较权重均按各自监督时域内、原生时间上六轴尺度归一化并按航次等权的开发验证损失，在 144 轮、5,904 次更新内选择。新增成员的选中轮次为 {min(x['best_epoch'] for x in curve)}–{max(x['best_epoch'] for x in curve)}，共同预算下 {sum(x['plateau'] for x in curve)}/27 达到原平台判据。联合收敛检查结束于第 {json.loads((OUT/'convergence.json').read_text())['plateau_epoch']} 轮。冻结预测重新计算 1 s 选模损失与训练记录的最大绝对差为 {check.abs_difference.max():.3g}。

开发验证为主分析，27 航次、2,851 窗，用于选模。权重冻结后在既有历史留出投影的 28 航次、3,382 窗补充评价。两队列分别估计。将同一 2 s 自主轨迹分别插值到 NED 速度与 FRD 机体角速度的原生观测时刻。C1→AVG 使用 Phase VII 同一实测拍边界与因果历史积分。各轴先窗内平均平方误差，再航次内等权平均窗，最后对航次等权取均值、开方。两个三维指标为对应三轴 RMSE 的欧氏范数。综合分为六个轴各自 RMSE 与对应 RAW 或 AVG persistence RMSE 之比的均值，1 表示与基线持平。每个种子先算指标，再取三种子均值。固定种子、航次级配对重抽 2,000 次，区间是逐项 95% 百分位区间。它们描述航次抽样变化，未校正多重比较。

下表统一在 (0, 2] s 全程计算。各自训练时域表 own_horizon.csv 则分别在 (0, 0.5]、(0, 1]、(0, 2] s 评分，预测任务随列改变。两队列的 performance_and_ranks.csv 同时列出四档共同前缀。paired_statistics.parquet 中 full 为累计前缀、endpoint 为最近原生时刻、interval 为四个互斥区间、growth 为连续二十个 0.1 s 区间。速度单位 m/s，角速度单位 rad/s。"""
    (HERE/"report_zh.md").write_text(head+"\n\n"+"\n\n".join(reports)+"\n")
if __name__=="__main__":
    main()
