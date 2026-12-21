# Mission V27 复现

[预设方案](program.md) · [结果和取舍](report_zh.md)。在 experiments/mission_local_simplification_v27 运行，使用项目 Python 3.11.14、torch 2.7.0+cu128、双 RTX 4090 和 i9-14900K。

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P="$HOME/anaconda3/envs/flap-train-gpu/bin/python"
CUDA_VISIBLE_DEVICES=0 "$P" train27.py debug
bash launch.sh
"$P" score27.py
"$P" plots27.py
```

- 本检出提供 Mission 归档及 V21–23 代码。依赖同级工作树 mission-model-finalization-v20 的 Wide 统计和时钟、mission-harmonic-history-v21 的 M14M10_T3、mission-history-audit-v22 的 WH、mission-time-sharing-v23 的 F4。旧模型用本检出 V23 effects_groups.csv.gz 的开发评分，抽查种子 17 第一架全部时段。新组名称 D27A/B/C 与旧别名隔离。
- 只启动一个队列。双卡按种子与候选交错分配，沿用 V21 UUID、空闲及每 1600 步断点机制。中断时重跑 launch，完整权重和预测已存在时跳过该成员。全部完成后复算只需最后两条命令。新权重、预测及日志均在 local，旧模块可能创建空目录。
- initial 记录调试与检查，members 的权重相对工作树父目录，旧训练时间取原日志，单窗耗时全部本轮实测。main 中后缀 20、120 分别表示 20–100、120–200 ms。curves 保留各 20 ms 和固定时段，near 为 20–200，all 为 20–1000。position 为积分预测速度并转回 NED 后对实测位移的误差，integrated_velocity_error 为速度误差的右端点积分。姿态和闭合 rad，速度 m/s，角速 rad/s，位置 m。
- deltas 中 delta 为前者减后者，percent 为差除以后者宏均值乘 100，seed 列为各自配对差，positive 是前者更差的种子数。B−F4 可由 B−A 与 A−F4 的同种子绝对差相加得到。
