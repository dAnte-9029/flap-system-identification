# Mission V30 复现

[预设方案](program.md) · [中文报告](report_zh.md) · [成员路径](members.csv)

从本目录运行，沿用本检出 Mission 数据、V19–V28 代码、同级工作树 mission-cross-date-v9 缓存及 mission-model-finalization-v20 Wide 统计和时钟。WH、B-V24、F 分别来自 V22、V28、V21 全训练归档。成员路径相对工作树父目录，同名 .npy 和 .csv 分别为开发预测和训练日志。

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
CUDA_VISIBLE_DEVICES=0 "$p" train30.py debug
bash launch.sh
"$p" score30.py
"$p" plots30.py
```

仅启动一个队列，调试见 initial.csv。实际使用 GPU 0（RTX 4090），种子 23 经用户允许改在同卡完成。队列 沿用 fit21 的空闲和 UUID 检查，1600 步断点，重启本轮相同配置可重跑 launch.sh，完整成员会跳过。已有预测只需最后两行。LeadStack 位于 WH.parts 和独立 W 共用的卷积入口，参数 base.base.layers.a 属于主干裁剪组，首值复制保留梯度。

main.csv 按模型、种子和时段列物理 RMSE，mean 为宏均值。curves.csv 含逐点和时段均值，near 为 20–200 ms，all 为 20–1000 ms。deltas.csv 记录双方误差、前者减后者、差除以后者的百分数及差值符号，+1 为退化。位置为速度积分转回 NED 后对实测位移的误差，integrated_velocity_error 为速度误差右端点积分。CSV 中速度 m/s，角速 rad/s，位置 m，角度和闭合 rad。

members.csv 中 prefix 为参考前缀最大偏差，tail 为 500 ms 起回到自身 W 的最大偏差。新增成员另列提前量向量末步范数 lead_norm 和 50 窗 CPU 恢复输出与训练保存物理预测的最大绝对数值差 replay_max。
