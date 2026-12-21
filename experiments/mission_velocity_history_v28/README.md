# Mission V28 复现

[预设比较](program.md) · [中文报告](report_zh.md) · [成员与权重路径](members.csv)

在本目录运行。沿用本检出的 Mission 数据和 V19–V27 实现，依赖同级工作树 mission-cross-date-v9 的缓存、mission-model-finalization-v20 的 Wide 统计和时钟，以及 members.csv 所列 V21、V23、V27 三组旧权重和同名 .npy、.csv。路径相对工作树父目录。

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
CUDA_VISIBLE_DEVICES=0 "$p" train28.py debug
bash launch.sh
"$p" score28.py
"$p" plots28.py
```

先确认没有其他队列。调试输出 initial.csv，每成员 3 步，wiring 是门前和门后探针的最大绝对误差。正式队列继承 fit21 的空闲检查、UUID 检查和 1600 步断点，重跑 launch.sh 跳过完整成员。新缓存只在 local。已有预测时仅执行最后两行，评分直接读取所有原预测，计时加载对应权重。

main.csv 的 20ms / 40ms 为单点，20 / 120 / 220 后缀为 20–100 / 120–200 / 220–500 ms。curves.csv 含逐点与区间，near 为 20–200 ms，all 为 20–1000 ms。角度和闭合 rad，角速 rad/s，速度 m/s，位置 m。deltas.csv 中 delta 为前者减后者，percent 为差除以后者宏均值乘 100，positive 为三种子中正差个数。训练时间取日志末行，推理计时含输入编码和物理量还原。
