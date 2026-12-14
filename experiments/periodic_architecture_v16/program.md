# E25 复现说明

起点 `c56af2f6f75d187fa420df69ab8223a2bb0b98a9` 的父提交为 V15 `dd428b49406ad5cfd6b0a8b5dfd3595482dd8802`。保留 [原计划](PLAN.md)。[research.yaml](research.yaml) 的 SHA-256 在首次表格计算前写入 results/design.sha256。历史原生读取前保存执行代码摘要至 results/locked.json。需要同级 V15 worktree 的原缓存及 V15 所用 V6 受限投影和开发原生记录。使用原项目环境，关闭字节码缓存和优化模式。

```bash
cd experiments/periodic_architecture_v16
P=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
$P -Bu run.py tables
$P -Bu run.py development
$P -Bu run.py history
$P -Bu run.py statistics
$P -Bu run.py verify
$P -Bu run.py paper
```

全流程用 `$P -Bu run.py all`。仅从图表 CSV 重绘用 `MPLCONFIGDIR="$PWD/cache/mpl" $P -B paper/plot.py --csv`。临时文件位于忽略目录 cache。运行中无需加载网络或生成预测。缺少清单成员时入口报错，表格主分析独立可用。

## 表和轨迹

- tables 在 V15 两群 flight_seed.parquet 上检查唯一键、航次笛卡尔积和窗口数。先写 results/群/table.parquet，按轴保留 A 和 J 两列 MSE、Delta、P、K。主族及正负族先存 cache/群.parquet，完整统计再逐行对照。符号检查用 V15 effects.parquet 的种子和点估计。对照 B、D 只用单次 input_B、input_D。
- inventory.py 核对缓存绑定、成员参数摘要、代码与清单。开发原路径读取。历史在 V16 内临时复制逐文件核对的预测及 JSON，由 fence.py 调用原 V11 Landlock 白名单，根 AGENTS.md 越界读取必须拒绝，exec 后 V12 checked 再验。只读 V6 授权投影。两群 index.json、reused.csv 记录来源、摘要和数量。读取使用 V15 Cache.get 再核对绑定标识及 NPZ 摘要。
- native.py 用 V15 inputs15 和 Geometry 核对原生索引与 V14 窗口、V15 cycles、mask 和 coverage。support.parquet 含每窗各通道点数、首末读出、首末原生支点秒数和预测节点序号，未入选 E24 的字段留空。原生读出由到达和出发线性插值后在原生周期积分。A 用原 arr、dep，分支替换 51–100 的到达和节点 50 的出发。H/N 仅按 selected 次序填入。以两通道参考最新右支点为截止，E24 另计相位右支点，最早非零节点至少 51。逐行检查非零积分支点，另用时间后缀重建掩码。比较实际六维 correction、context、base 与预期符号及位置。
- E23 逐点复算所有 J、P、K，path.parquet 存 T、I、r2 和 net（两处 Δ 减两条单独 Δ 之和）。harmonic.parquet 存 E24 共同支持的 C/H/N，reconstruction 只对 H 有定义。所有量先在窗口内等权，再对航次内窗口等权。用 V2 累积积分及独立节点查找在两群各自排序首航次检查全部成员与可用条件。结果及最大差见 native.json。

## 配对统计

paired.py 逐群排序航次，用同一 2,000 行多项计数矩阵重抽，种子固定等权。effects.parquet 单位为 (rad/s)²，lambda 无量纲。模型 diff 为 Transformer 减 TCN。C 为 E23 输入减 f，plus 为加 f，minus_plus 为前者减后者。base 为仅改累加起点，both 为同时改两处，both_base 为两者之差。subC、H、N、H_N 属 E24。lambda 每次用汇总 K 和 P 重算，要求各次 P 超过配置下限。lo/hi 为逐项百分位，sim_lo/sim_hi 为族内同步界限，只对预定统计量填入。每族按逐列样本标准差标准化重抽与点估计之差，取逐次绝对最大值的 95% 分位数。同步区间排零且三种子同向才给出稳定判定。完整四族见 [hypotheses.csv](results/hypotheses.csv)。verify.py 直接取 V15 航次行，展开重复索引重建主族，另检验七组合成几何关系。数值核验见 [verification.json](results/verification.json)。

开发调试中解决了本地模块与旧 study 模块重名、初步统计误含不完整通路族、E24 重构量筛选后索引未对齐三处问题。最终先单独跑主族与正负族，保留 selected 的源索引，重跑后逐航次重构量与 V15 对齐。未调整支持、分族或判据。

最终使用 run.py all 从头通过。完整统计中通路族增加的同步字段仅在全量阶段有定义，跨阶段检查对所有共同记录逐值比较种子、点估计和百分位区间，对初步已完成的主族与正负族再逐值比较判定和同步字段。最终四族全部纳入，无零方差项。
