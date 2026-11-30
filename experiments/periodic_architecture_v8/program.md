# Phase VIII 冻结模型诊断

运行目录为本文件所在目录，解释器为 `/home/zn/anaconda3/envs/flap-train-gpu/bin/python`。数据接口从同级 V2–V7 工作树解析历史档案。数据范围、估计量和固定种子见 research.yaml。所有程序均不调用优化器。

1. `archives.py` 对照历史 SHA256 核对模型和预测，检查两套窗口与原生轨迹的连接，生成 identity.csv。E1/E2 使用 15 个 C1 长监督成员，E4 使用 90 个 C1/C2/C3 成员。E3 使用 114 个短、长监督 C/D 成员，其中 D 组仅使用实际存在的架构与时域。
2. 对 development 和 historical_holdout 分别运行 `decomposition.py POP`。加 smoke 参数可先验证单窗平均及平方误差恒等式。运行 `summary.py`、`harmonics.py` 导出误差分解及逐阶图表。
3. `verify.py` 在五架构核对自主、真实起点、重置边界和有限缓存梯度。对两个人群运行 `diagnostics.py POP DEVICE` 计算动力学节点的状态、记忆重置及扰动误差。运行 `native_run.py POP DEVICE` 将局部预测投影到各自原生时钟。对自主模式直接读归档，诊断模式逐步输入真实状态并从其计算增量。运行 `evidence.py state`、`evidence.py native`。
4. `conditions.py` 在开发窗口确定各轴分组阈值，同阈值评价历史留出。高减低只比较两组均有支持的航次。连续关联为各航次内 Spearman 系数的等权均值。各相对量均在同一窗口上配对。
5. `sensitivity.py POP` 在每航次的时间中位窗口验证梯度和扰动。正式结果由 `full_history.py POP DEVICE` 覆盖全部窗口并在航次内归约。`evidence.py history` 汇总梯度幅值、95% 质量后缀和扰动曲线。开发与历史留出独立统计。
6. 统计比较在固定三种子内先取均值，以航次为单位配对重抽 2,000 次，报告百分位区间。窗口级特征表中的模型列为六轴分别在本地测量时间上的 2 s RAW MSE。误差差值保留平方物理单位。

逐阶时间统计及相位角误差由 harmonic_time.py 导出。conditional_members.py 保存逐航次逐种子条件均值，target_conditions.py 比较相同条件下的 RAW 与三种 AVG 读出。interactions_v8.py 汇总早晚时段与扰动方向对照，paper_tables.py 输出条件化及递推的论文表格。check_history_inputs.py 核对重编码历史的全部输入。validate_release.py 检查完整成员、窗口、数值、有限缓存支持和 PDF 文件。
