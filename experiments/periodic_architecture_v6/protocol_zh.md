# 路线 A · 两个历史留出日期的冻结复评协议

**评价声明**　路线 A 检验当前 105 个冻结模型在本系列训练、归一化、选模以外日期的表现。2026-09-08 的 6 架和 09-19 的 22 架全部出现在另一套模型及协议的历史性能评价中，研究者据此修订过论文结论。本研究的模型、主要问题、样本准入及判据早于本次复评冻结。路线 B 要求额外的项目级使用史和观测合同证据，采用单独名册、授权、输出和论文列。Phase V-A 的独立性审计状态为 `not_passed`。[原审计](../periodic_architecture_v5/independence_zh.md) · [原评价协议](../periodic_architecture_v5/protocol_zh.md)

## 总体、权限与身份

路线 A 的总体由 `velocity_rate_multistep_v1` 的已注册主采样物理飞行确定，每行含日志 SHA、原路径、飞行序号和日期。名册 SHA-256 为 `968d8694fe118cbc60c8012027c863f93018ea75f4105be1b56d43ff001b68c5`；入口要求它同时匹配原生注册清单与 Phase V 的逐架审计。10 月 13 日的 5 架属于稀疏组，在读取样本前排除。仅从 28 个身份中按原规则形成最终有效窗，沿用原来每架的原生窗口顺序、历史命令筛选和固定步距。[路线 A 名册](historical_roster.csv) · [身份与授权实现](scope.py)

唯一允许的历史留出身份为 `historical_holdout`。`--preflight` 仅核对元数据与冻结文件。正式执行需先获得用户明确评价这两个历史留出日期的指令，由执行者将原文保存在授权 JSON 的 `user_instruction`，并记录 `evaluation=historical_holdout`、`approved=true`、`roster_sha256` 和 `protocol_lock_sha256`。两项哈希分别为上文的名册哈希和下文的协议哈希。授权记录是可复核的执行记录；本次 F1/F2 没有签发。入口拒绝缺失、错误总体或错误锁的授权。Phase V 原入口仍在其独立性条件下工作。元数据扫描和开发回放均不构成正式评价授权。

## 原生观测、推理与统计

- 复用 Phase V 的协议锁 `e2e35864db3a8b92e8eff7e25633bab063ed9b065f1b61779574e4c3ce74acbd`。在按身份投影后的原分区调用同一历史构造、控制缓存、一拍因果平均和六轴准入代码；归档各来源的注册父哈希与实际投影哈希。状态和姿态按原生观测及可用时刻对齐，按原有连续支持、窗口身份、控制历史、固件、端点容差和缺口规则处理。每个日期、架次列出候选、历史合格、控制合格、准入窗及排除原因。稀疏组和原生支持不足均无替代观测。
- 对冻结清单的每个权重核验 SHA、训练尺度和物理推理设备，使用相同输入、AVG 或 RAW 初值和记录控制，0.4 s 历史、20 ms 递推到 2 s。输出包含每个成员的预测轨迹、哈希、逐架 MSE、实际窗和原生点支持。训练数为零。[105 个冻结模型](../periodic_architecture_v5/results/frozen_models.csv) · [原生构造](prepare_cohort.py) · [冻结推理](cohort_predict.py)
- 沿用架次等权、种子 17/29/43、2,000 次整架次配对 bootstrap。分别计算合并架次和每个日期的效应，报告每种子的方向和区间。0.2、0.5、1、2 s 均给全窗与端点，另给四个互斥区间、TCN 缓存边界、六轴、速度/角速度向量、持续值、六轴综合分及 RAW→AVG 的去真实前缀和固定拍长敏感性。
- 核心 RQ2 比较 C2/C3 的 2 s 全窗慢 vD，给出 GRU、TCN 在三个训练时域的收益、架构差、训练时域差、三重差分。RQ1 报五架构在 0.5 s 的慢角速度收益，以及两任务各自的排序与十组架构配对；RQ3 报两个时域的残余收益和变化、长监督 TCN 的速度、角速度和综合分。正收益方向遵循原定义。预注册方向须三个种子同向且 95% 区间排除零；相反方向、种子分歧、近零及单架支持按原判据披露。两个日期分别解读。[16 项方向及主要指标](../periodic_architecture_v5/results/registered_comparisons.csv) · [统计入口](report_metrics.py)

## 可复现入口

从本目录用仓库规定的解释器运行以下两个命令即可分别核对名册和复现开发数据。

```bash
/home/zn/anaconda3/envs/flap-train-gpu/bin/python run_evaluation.py historical_holdout --preflight
/home/zn/anaconda3/envs/flap-train-gpu/bin/python run_evaluation.py development_replay
```

历史授权到达后，同一程序接受 `historical_holdout --authorization <授权记录.json>`。预测和统计归入单独的 `results/historical_holdout/`。该目录必须尚不存在，执行失败会留下失败原因。若没有合格窗，归档日期与逐架准入表并明确记录零支持。正式效应仅在完整的冻结预测和统计成功后报告。[统一入口](run_evaluation.py)

路线 B 的预备条件是有身份可追溯、无已知性能暴露且可用相同原生合同构造的数据；具体准入窗只能在该路线获得授权后确认。新实飞应先登记日志身份、平台、固件、日期、架次和用途，将全部符合标准的飞行独立封存，再应用相同评价。两条路线分别报告支持范围与研究结论。
