# Mission V31 复现

[预设方案](program.md) · [中文报告](report_zh.md) · [成员清单](members.csv)

从本目录运行，沿用当前检出的 Mission 数据及 V19–V28 代码。依赖同级工作树 mission-cross-date-v9 缓存、mission-model-finalization-v20 的 Wide 统计和时钟，以及 V28 的 B-V24 和 V21 的 M14M10_T3 全训练末步归档。成员路径相对工作树父目录，同名 .npy 为开发预测，.csv 为训练日志。

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
CUDA_VISIBLE_DEVICES=0 "$p" train31.py debug
"$p" launch.py
"$p" score31.py
"$p" plots31.py
```

调试使用空闲卡生成原采样计划，卡 0 忙时可设为 1。仅启动一个正式队列，按空闲卡分种子，沿用 fit21 的 UUID 检查、每 1600 步断点与占用退出。重跑 launch.py 接续同配置中断进度，跳过完整成员。已有预测和设备记录只需最后两条命令。新权重、原预测、设备记录和训练日志均存于 local。initial.csv 中 probe_max 为非零读出与逐时刻独立计算的最大绝对差。members.csv 中 device 为新训练的卡号及 UUID，旧组不推测设备。prefix、tail 分别为参考前缀和自身 W 退出偏差。four_cell_tail_max 为同种子四格从 500 ms 起全开发预测八维最大极差，replay_max 是 50 窗恢复重放差。

main.csv 按模型、种子、时段列物理 RMSE，mean 为宏均值。curves.csv 含逐点和区间均值，near 为 20–200 ms，all 为 20–1000 ms。deltas.csv 中 delta 为前者减后者，percent 为差除以后者的百分数，direction 为差值符号。interaction.csv 的 I 为 (C−B)−(A−R)，percent_R 为 I 除以 R 的百分数。速度 m/s，角速 rad/s，位置 m，角度及闭合在 CSV 中用 rad。position 比较预测速度积分转回 NED 后的位移与实测位移，integrated_velocity_error 为速度误差的右端点积分。
