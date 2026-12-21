# Mission V29 复现

[固定方案](program.md) · [中文报告](report_zh.md) · [成员路径](members.csv)

从本目录运行项目 Python。沿用本检出 Mission 数据与 V19–V28 代码、同级工作树 mission-cross-date-v9 缓存和 mission-model-finalization-v20 Wide 统计与时钟。F 读取原 V21 M14M10_T3，B-V24 读取原 V28 local，均为 V28 同一批全训练末步成员。members.csv 的路径相对工作树父目录，同名 .npy 为开发预测，.csv 为训练日志。

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
CUDA_VISIBLE_DEVICES=0 "$p" train29.py debug
bash launch.sh
"$p" score29.py
"$p" plots29.py
```

调试记录见 initial.csv。正式队列使用两张 RTX 4090，先检查无重复队列，沿用 fit21 空闲检测、UUID 核对、每 1600 步断点。仅对本配置在 local 中的中断进度重跑 launch.sh，完整成员跳过。已有预测只运行最后两行。模型构造先实例化原模板，单独按种子重置 CPU 随机流，重走 V20 初始化顺序并独立深拷贝窄 W，D 和 H 沿用各自模板。

main.csv 按模型、种子和时段列绝对 RMSE，mean 为宏均值。curves.csv 包含各提前量与时段均值，all 为 20–1000 ms，near 为 20–200 ms。deltas.csv 含六种配对的双方绝对值、前者减后者、差除以后者的百分数及差值符号，+1 表示退化。位置为积分预测速度转回 NED 后对实测位移的误差，integrated_velocity_error 为速度误差右端点积分。速度 m/s，角速 rad/s，位置 m，角度与闭合 rad。

members.csv 中 prefix 与 tail 为各模型小批量参考前缀和自身 W 退出检查，same_width_max 是同宽同种子两份完整预测从 500 ms 起八维物理输出的最大绝对数值差。独立训练的差异仅作诊断，结合宽版参照、初始张量、采样、优化记录和梯度隔离判断。
