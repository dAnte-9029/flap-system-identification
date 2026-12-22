# Mission 2C

[中文报告](report_zh.md) · [预注册](program.md) · [留出预测图](transfer.png)

任务书来自 handoff/mission-2c 的 eacc3db5227902ab1f5e7f7db3037e082ea3e07e 本目录 PROMPT.md。结果从 324bd1162aea042c535ed5ff4297e658d9cf45e1 分出，预注册 9647b9f6527cf3455fc35b63f928790c6a7ba9e8。

在原服务器 .worktrees 下的结果树本目录运行。需要 V25 sources.csv 指定的 V21 训练折成员及各折 B1 归档、本树 mission_output/archive 的 train 名单和 y/head/u/phase、2A 原结果树 local/locked.npz 中 sel 和 clocks.json、2B 原结果树 local 的 d.csv、wave.npz 和九份折种子缓存。复用父版本 inputs.py、frozen.py 的受限加载和网络定义，不运行旧训练入口。Linux fork 并行九项，保持断言开启。

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
py=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
"$py" transfer.py
"$py" score.py
"$py" figure.py
```

- transfer.py 完成身份检查、训练日期冻结推理与岭解、留出预测锁定及掩码检查。audit.csv 逐成员列键、采样、P2 延迟和数值残差，fit.csv 是拟合侧双轴 MSE，dropped 为含截距设计矩阵的零基列。逐窗量和系数只保存在 local/。
- score.py 只在所有成员完成后执行。summary.csv 与 pairs.csv 分别为留出预测和差值。daily、folds、seeds、members 按日期、折、种子、折×种子列组 MSE 和左减右的差，列名后缀为轴。pairs 中 right / left 表示通过预注册稳定性规则的获益方，uncertain 表示未通过。
- baseline_check.csv 核对 2B 真实基准，independent.csv 核对独立岭解与评分。最后才读 2B oracle_members.csv，单列 bound_gaps.csv，L 使用评分标签，P=E−L。figure.py 只读真实成绩。
