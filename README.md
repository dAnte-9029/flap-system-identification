# Phase X 轻量研究归档 · 结果索引

五架构、三种预测配置、三个训练时域、三个固定种子，共 135 个模型。新增的 27 个 1 s 成员均在共同预算 144 epochs、5,904 次更新内达到既有收敛判据。开发验证为主分析，历史留出只涵盖此前冻结的 28 个航次。

| 研究材料 | 入口 |
|---|---|
| 结论、证据表与论文主线 | [中文研究报告](experiments/periodic_architecture_v10/report_zh.md) |
| 论文图表 | [38 页 PDF](experiments/periodic_architecture_v10/paper/supplement.pdf) · [独立矢量图与 LaTeX 表格](experiments/periodic_architecture_v10/paper) |
| 模型身份 | [完整 135 模型清单](experiments/periodic_architecture_v10/results/matrix_135.csv) · [权重 SHA256 与本地绝对路径](experiments/periodic_architecture_v10/results/local_weight_paths.csv) |
| 训练及选模 | [冻结配置](experiments/periodic_architecture_v10/research.yaml) · [27 组训练曲线、配置及选模记录](experiments/periodic_architecture_v10/results/members) · [选模损失复算](experiments/periodic_architecture_v10/results/validation_selection_check.csv) |
| 开发验证 | [性能及架构排名](experiments/periodic_architecture_v10/results/development/performance_and_ranks.csv) · [配对差及区间](experiments/periodic_architecture_v10/results/development/paired_contrasts.csv) · [各自训练时域](experiments/periodic_architecture_v10/results/development/own_horizon.csv) |
| 历史补充 | [性能及架构排名](experiments/periodic_architecture_v10/results/historical_holdout/performance_and_ranks.csv) · [配对差及区间](experiments/periodic_architecture_v10/results/historical_holdout/paired_contrasts.csv) · [各自训练时域](experiments/periodic_architecture_v10/results/historical_holdout/own_horizon.csv) |
| 全时段、轴及固定种子结果 | [开发统计](experiments/periodic_architecture_v10/results/development/paired_statistics.parquet) · [历史补充统计](experiments/periodic_architecture_v10/results/historical_holdout/paired_statistics.parquet) |
| 航次级 bootstrap 输入 | [开发逐航次误差](experiments/periodic_architecture_v10/results/development/flight_seed_axis_mse.parquet) · [历史补充逐航次误差](experiments/periodic_architecture_v10/results/historical_holdout/flight_seed_axis_mse.parquet) |
| 一致性核查 | [完整实验核查](experiments/periodic_architecture_v10/results/release_checks.json) · [归档核查](archive_checks.json) |
| 实验实现 | [Phase X 训练、评价、统计与绘图代码](experiments/periodic_architecture_v10) · [共享 Phase VII 入口](experiments/periodic_architecture_v7) |

## 复算

从归档根目录运行以下命令。使用与实验一致的 Python 环境，依赖 NumPy、pandas、PyArrow 和 Matplotlib。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/zn/anaconda3/envs/flap-train-gpu/bin/python experiments/periodic_architecture_v10/replay_archive.py
```

两个输入表包含 135 个成员对应的四条读出、RAW 和 AVG persistence、各预测时段及六轴航次 MSE。脚本直接调用完整实验的 summarize 函数，按航次配对重抽 2,000 次，再核对 95% 区间、三个种子值、架构排名及配对表。完整训练与从原生观测重新评分的入口依赖原工作区中的历史代码和缓存。

## 来源

- Phase IX 远端来源提交为 [434378d2818db258b390bce27b413836ec50291d](https://github.com/dAnte-9029/flap-system-identification/commit/434378d2818db258b390bce27b413836ec50291d)。
- 完整 Phase X 本地提交为 `045f8939ad800bd928c4b3cb0c5a19f948ef9047`，其父提交为上述 Phase IX SHA。本地分支为 `research/periodic-dynamics-architecture-comparison-v10`。
- 轻量分支 `research/periodic-dynamics-architecture-comparison-v10-lite` 以独立根提交保存筛选后的证据。完整本地工作区位置为 `/home/zn/flap-system-identification/.worktrees/periodic-dynamics-architecture-comparison-v10`。本地路径以归档时的布局为准。
