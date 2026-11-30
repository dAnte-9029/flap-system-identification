"""Populate the Chinese results tables directly from the archived paired statistics."""
import json
import numpy as np
import pandas as pd
from paper_results import PAPER, POPS, REGIMES
from interactions import OUT, HERE, METRICS, MODELS

def table(headers,rows):
    return "\n".join(["|"+"|".join(headers)+"|","|"+"|".join(["---"]*len(headers))+"|",
                      *["|"+"|".join(map(str,row))+"|" for row in rows]])

def cell(r):
    return f"{r.value:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]"

def direction(r):
    seeds=[r.seed17,r.seed29,r.seed43]
    if r.lo>0 and min(seeds)>0: return "+"
    if r.hi<0 and max(seeds)<0: return "−"
    return "?"

def main():
    allstats={pop:pd.read_parquet(OUT/pop/"statistics_all.parquet") for pop in POPS}
    out=["# Phase VII · 扑翼运动表示、架构、监督时域与递推时间", 
         "使用同一批历史控制窗和原生六轴观测。开发验证 27 架、2,851 窗，九月历史留出 28 架、3,382 窗，后者两日分别为 6 架、719 窗及 22 架、2,663 窗。五种架构在 0.5 s、2 s 监督下均有 C1（RAW 历史、初值和目标）、C2（RAW 历史、AVG 初值和目标）、C3（AVG 历史、初值和目标）及三个固定种子。GRU、TCN 另有 1 s 监督。C1→AVG 使用同一因果拍平均读出，和 C2/C3 比较同一慢变目标。",
         "新增 MLP、LSTM、Transformer 各 9 个长监督模型。开发选模仅用本时域验证损失。本轮见过原先 105 个模型的留出结果才提出补齐五架构矩阵；涉及新增权重的九月效应均属补充评价。原两日留出有其他研究的性能使用史。旧 C 组 81 个、D/E 组 24 个成员各自用已存预测复算。原生评分器在全部原有统计口径上逐架核对原结果，新增 20 个连续 0.1 s 时间段。",
         "每项 RMSE 先按原生测点和窗口形成逐架 MSE，再将各架等权平均、开方，最后平均三个种子。速度或角速度向量取对应三个轴 RMSE 的二范数。六轴综合分为各轴 RMSE 除以同目标持续值 RMSE 后的均值。配对 95% 区间使用 2,000 次整架次有放回重抽样，同一抽样用于所有配对成员。单项区间条件于种子 17、29、43，众多描述性比较的区间未作多重比较校正。百分比为模型误差差除以参照误差，正号表示改善。交互差分使用原单位。",
         "## Experiment I · 目标、监督时域与五架构排序",
         "0.5→0.5 是短时域内预测；0.5→2 是含时域外递推的整个 2 s 窗口；2→2 是长时域内预测。纯域外误差另读 (0.5,1]、(1,2] 两段。下表按同目标持续值归一化的六轴综合分排列，各行由小至大。"]
    rows=[]
    for pop,d in allstats.items():
        for n,h in REGIMES:
            g=d.query("kind=='rmse' and scope=='full' and metric=='relative_score' and steps==@n and horizon==@h")
            label="开发" if pop==POPS[0] else "历史留出"
            rows.append([label,f"{n/50:g}→{h:g}",*["、".join(g[g.path==p].sort_values("value").model.str.upper()) for p in ("C1_raw","C3")]])
    out.append(table(["队列","训练→预测 / s","RAW 自身目标 C1","AVG 自身目标 C3"],rows))
    out.append("五架构的长监督收益如下，分别在 2 s 全窗同一路径内用短监督误差减长监督误差。每格为六轴综合分变化，同时给出相对短监督误差的改善率。")
    rows=[]
    for m in MODELS:
        cells=[]
        for pop,d in allstats.items():
            g=d.query("kind=='long_supervision' and model==@m and scope=='full' and horizon==2 and metric=='relative_score'").set_index("path")
            cells.extend([f"{g.loc[p].value:+.4f} ({g.loc[p].pct:+.1f}%)" for p in ("C1_raw","C2","C3")])
        rows.append([m.upper(),*cells])
    out.append(table(["模型","开发 C1","开发 C2","开发 C3","留出 C1","留出 C2","留出 C3"],rows))
    out.append("在共同慢目标上比较先预测 RAW 再平均与直接训练 AVG。下表给出 C1→AVG 误差减 C3 误差的六轴综合分，正值表示直接 AVG 较优。相同的六轴分母来自该评价窗的慢持续值。")
    rows=[]
    for m in MODELS:
        cells=[]
        for pop,d in allstats.items():
            for n,h in REGIMES:
                x=d.query("kind=='direct_avg' and model==@m and scope=='full' and steps==@n and horizon==@h and metric=='relative_score'").iloc[0]
                cells.append(cell(x))
        rows.append([m.upper(),*cells])
    out.append(table(["网络","开发 0.5→0.5","开发 0.5→2","开发 2→2","留出 0.5→0.5","留出 0.5→2","留出 2→2"],rows))
    out.extend(["## Experiment II · 历史表示、架构与误差增长",
                "G 表示同一 AVG 目标上 C3 的 RMSE 减 C2 的 RMSE。正值表示 RAW 历史有益。表中为 2 s 全窗慢垂向速度，单位 m/s。ΔG 表示 2 s 监督收益减 0.5 s 监督收益。"])
    rows=[]
    for m in MODELS:
        cells=[]
        for pop,d in allstats.items():
            g=d.query("scope=='full' and horizon==2 and metric=='vD' and model==@m")
            for kind,n in (("history",25),("history",100),("history_horizon",100)):
                cells.append(cell(g[(g.kind==kind)&(g.steps==n)].iloc[0]))
        rows.append([m.upper(),*cells])
    out.append(table(["网络","开发短 G","开发长 G","开发 ΔG","留出短 G","留出长 G","留出 ΔG"],rows))
    out.append("下表刻画收益开始出现的时间。在 0.5 s 监督下分别给出监督覆盖的前半秒、两个纯域外时段的慢 vD 历史收益。最后一列给出 2 s 监督的最后一秒。单位为 m/s。")
    rows=[]
    for pop,d in allstats.items():
        for m in MODELS:
            g=d.query("kind=='history' and model==@m and metric=='vD'")
            cells=[]
            for n,sc,start,h in ((25,"full",0,.5),(25,"interval",.5,1),(25,"interval",1,2),(100,"interval",1,2)):
                cells.append(cell(g[(g.steps==n)&(g.scope==sc)&(g.start==start)&(g.horizon==h)].iloc[0]))
            rows.append(["开发" if pop==POPS[0] else "历史留出",m.upper(),*cells])
    out.append(table(["队列","网络","短训 (0,0.5]","短训 (0.5,1]","短训 (1,2]","长训 (1,2]"],rows))
    out.append("以下用九个指标展示时域变化的通道依赖性。每格为历史收益从短监督到长监督的变化方向，+ 或 − 要求三个种子同向且区间排除零，? 包含小效应和分歧。该符号用于描述补充结果。")
    for pop,d in allstats.items():
        rows=[]
        for m in MODELS:
            g=d.query("scope=='full' and horizon==2 and kind=='history_horizon' and model==@m").set_index("metric")
            rows.append([m.upper(),*[direction(g.loc[k]) for k in METRICS]])
        out.append(("开发验证" if pop==POPS[0] else "历史留出")+"\n\n"+table(["模型",*METRICS],rows))
    out.append("两日留出各自对 2 s 慢 vD 历史收益变化（ΔG）的支持如下。9 月 8 日只有 6 架，9 月 19 日有 22 架；合并列按架次等权。")
    by_date={day:pd.read_parquet(OUT/"historical_holdout"/f"statistics_{day}.parquet")
             for day in ("2026-09-08","2026-09-19")}
    rows=[]
    for m in MODELS:
        cells=[]
        for d in by_date.values():
            row=d.query("model==@m and kind=='history_horizon' and scope=='full' and horizon==2 and metric=='vD'").iloc[0]
            cells.append(cell(row))
        rows.append([m.upper(),*cells])
    out.append(table(["网络","9 月 8 日 ΔG [95% 区间]","9 月 19 日 ΔG [95% 区间]"],rows))
    out.append("图中实线是 RAW 历史，虚线是 AVG 历史；颜色和同色竖线标明监督时域及其终点。横坐标为 0.1 s 互斥时间段中点，纵坐标使用该段内实际原生测点。累计全窗 RMSE、端点、各段 RMSE 及基线均可追溯至逐架统计。")
    for pop in POPS:
        out.append(("开发" if pop==POPS[0] else "历史留出")+"图 · "+" · ".join(f"[{m.upper()}](paper/{pop}_{m}_growth.pdf)" for m in MODELS))
    out.extend(["## Experiment III · 在相同 AVG 历史上增加残余",
                "复用已冻结的 GRU、TCN 配对，D1 使用 AVG 加零通道，D2 使用 AVG 加 RAW−AVG。两组具有相同的初值、目标及输入维数。D1 减 D2 为正表示残余有益。以下列出四个 2 s 全窗指标的收益。"])
    ds=pd.read_parquet(PAPER/"experiment_iii_archived.parquet")
    rows=[]
    for (pop,m,n),g in ds.query("variant=='moving' and kind=='gain' and scope=='full' and horizon==2").groupby(["population","model","train_steps"]):
        g=g.set_index("metric")
        rows.append([pop,m.upper(),n/50,*[cell(g.loc[k]) for k in ("vD","velocity","rate","relative_score")]])
    out.append(table(["队列","架构","训练 / s","慢 vD (m/s)","速度向量 (m/s)","角速度向量 (rad/s)","综合分"],rows))
    out.append("两种架构的垂向残余收益在长监督下均收窄。TCN 在历史留出上的长监督垂向收益接近零，但速度、角速度和综合分仍有正收益。残余同时包含快速非周期运动、拍内振荡和测量噪声。本实验只识别这些观测联合提供的预测价值。[开发残余增长图](paper/development_tcn_residual_growth.pdf) · [留出残余增长图](paper/historical_holdout_tcn_residual_growth.pdf)")
    out.extend(["## 完整结果与证据范围",
                "主表、补充表与矢量图汇编见[论文结果 PDF](paper/results.pdf) 和 [LaTeX 入口](paper/results.tex)。[各排序与区间](paper/rankings.csv) · [新增权重与归一化身份](results/supplemental_models.csv)。",
                "明细中 rmse 为绝对误差，gain_vs_hold 为相对持续值的收益，long_supervision 是同一路径长监督相对短监督的收益，history 是 C3 减 C2，history_horizon 是历史收益变化，history_horizon_pair 表示本架构的变化减参照架构的变化。architecture_gain 表示参照架构误差减本架构误差。列 lineage 标出仅原成员或涉及新增成员。百分比只对具有明确参照 RMSE 的量计算。相邻等长区间的收益差及架构排序图见[监督边界分项表](paper/history_boundaries.pdf)。每个日期同目录保留独立文件。"])
    for pop in POPS:
        out.append(f"[{pop} 全指标、逐种子及区间](results/{pop}/statistics_all.parquet) · [原模型逐架误差](results/{pop}/original/flight_mse.parquet) · [新增模型逐架误差](results/{pop}/supplement/flight_mse.parquet) · [残余轨迹分段统计](results/{pop}/residual_growth.parquet)")
    out.insert(1, """**五种架构在短监督下对历史表示的敏感性，主要在超出训练时域后显现。** 在九月留出的前 0.5 s，五种架构的慢 vD 历史收益点估计都在 −0.0031 至 +0.0073 m/s 内。到最后一秒，Transformer 达到 +0.7487 m/s，TCN 为 −0.2820 m/s。将监督延长到 2 s 后，同一最后一秒的收益分别为 +0.0002 和 +0.0108 m/s。开发验证中，短监督的最后一秒也出现相同架构分化。该结果说明评价窗口中有多少时间得到训练监督，会改变对输入表示和架构的判断。

**Experiment I 的排序变化以 Transformer 最为明显。** 两个队列中，短监督递推到 2 s 时，Transformer 在 RAW 和 AVG 自身目标上均排第五。2 s 监督时，其 RAW 排名均升至第二；AVG 为开发第一、历史留出第二。历史留出上长监督 TCN 相对 Transformer 的 AVG 综合分优势仅 +0.0046 [−0.0002, +0.0098]，排名不足以确立两者的优劣。在相同 2 s 评价下，五种架构、三条训练路径的长监督综合分均降低，历史留出改善幅度为 22.5%–72.1%。

**Experiment II 中，缩小的是慢 vD 的架构差异。** 长监督下五架构的留出收益点估计均在 +0.0010 至 +0.0113 m/s，其中仅 GRU 同时满足三个种子同向且区间排除零。LSTM 的区间为正但种子 29 为负。角速度向量表现不同，例如长监督下 MLP 的留出收益为 −0.0021 [−0.0029, −0.0012] rad/s，GRU 为 +0.0050 [+0.0035, +0.0064] rad/s。数据仍允许通道和架构特有的收益或代价。误差增长的时间位置可以由轨迹确定，产生这些差异的网络内部机制仍未识别。

**Experiment III 保留既有结论。** 在完全相同的 AVG 基础历史上提供残余，与将 AVG 历史整体换成 RAW 是两种不同的实验。长监督 TCN 的留出慢 vD 残余收益为 −0.0002 [−0.0107, +0.0070] m/s，而六轴综合分改善 +0.0099 [+0.0069, +0.0128]。""")
    out.append("27 个成员均在 144 轮、5,904 次更新通过平台判据。按已保存的轨迹独立复算本时域验证损失，与选模日志最大绝对差为 0.000031。两个队列各核对 4,536 行原模型绝对误差统计，最大差低于 6 × 10⁻¹⁵。[训练平台](results/convergence.json) · [选模损失复算](results/validation_selection_check.csv) · [结果核验](results/verification.json)")
    (HERE/"report_zh.md").write_text("\n\n".join(out)+"\n")
if __name__=="__main__": main()
