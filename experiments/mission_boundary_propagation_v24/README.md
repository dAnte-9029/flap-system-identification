# Mission V24 复现与结果索引

[训练前方案](program.md) · [中文报告](report_zh.md)。以 V23 提交 5236fa36a4c1c23d9ad3acd200df7f9ab3e4833e 为父版本。交接文本来自 handoff/mission-v24 的 3d367b20ddc4bdc8a8952f2abbc9d0f74b73ef47。所有命令在本目录执行。需要同级只读工作树 mission-cross-date-v9 的网格、mission-model-finalization-v20 的 wide 权重与预测、mission-harmonic-history-v21 的 WD/S24/F、mission-time-sharing-v23 的 WD4/F4。本检出提供 mission_output/archive 和全部 Python 模块。导入旧代码会创建空 local 目录，研究输出仅在本目录。

环境为 Python 3.11.14、torch 2.7.0+cu128、numpy 1.26.0、pandas 2.3.3、matplotlib 3.10.3，i9-14900K，RTX 4090 ×2，驱动 580.173.02。GPU 0 (GPU-3c1b267e-85c0-d179-2a14-4ae44cc6a267) 负责 17、42，GPU 1 (GPU-8779821a-e3ac-305e-698b-553198b51b1f) 负责 23。仅启动一个队列。训练继承 V21 设备 UUID 校验及空闲检查，每 1600 步存断点并检查占用，退出码 75 时等待重试。已有三份完整 S4 时跳过 debug 和 launch。若只有权重缺预测，先通过 core24.restore 与 physical 重放，训练入口会阻止覆盖。

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
P=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
"$P" align24.py
CUDA_VISIBLE_DEVICES=0 "$P" train24.py debug
bash launch.sh
"$P" analysis24.py
"$P" verify24.py
"$P" replay24.py
"$P" independent24.py
for split in dev train; do
  for s in 17 23 42; do "$P" boundary.py "$split" "$s"; done
  "$P" summarize.py "$split"
done
"$P" audit24.py
"$P" plots24.py
```

- sources 为输入 SHA256、有序键与旧组归档，boundary_checks 为 W 重放及折权重、预测、采样。initial 为从头初始化与采样，artifacts 为 S4 归档。learning 每 800 步汇总损失、梯度范数和裁剪。cost 为单线程单起报热身 10 次后 100 次计时。replay、independent、kinematic、static、prefix 记录核验。terms 是门前 D/H 与残差内积及门后收益。
- dev 与 train 分别是开发与整日折外。raw 保留架次种子逐步值，curve 和 bands 为宏均值。R/T 表示滚转/俯仰，step、int、C、att、inc 为增量、积分、闭合、姿态误差、增量误差的 RMS（mrad），mean 后缀为有符号均值。P 为峰高，端点缺省。true 为实测闭合，ref 为三路原量纲相邻变化 RMS。base、D 是内置主干及局部修正的相邻角增量 RMS，cross 为两者乘积均值的两倍（mrad²），由归档减重放底座得到，门后有舍入残差。逐窗有符号数组在 local/*signed.npz。location 中 localMax 是以 at 为中心左右一格内最大 C 的时刻，边界截断。layers 给出相邻特征差，folds 给出三折各自曲线。
- peak、change、band 为各干预或模型减 W 的配对差，F4_minus_F 单列压缩差。B 的 means、energy 分别给出六组时段与两拍均值，effects、beats 为四边及交互，groups 是架次种子原值，members 是种子宏均值，omit 的 date 表示被剔除日期。B 角度用 rad，p2/q2 为物理 MSE。coverage 的 crossing_fraction 表示拍末超过 500 ms 的窗口比例，off_fraction 为平均超出时长占拍长比例。
- 配对 CSV 的 flight/date/seed 文件保留对应单位的有符号差，汇总的 flights/dates/seeds 是严格正值数。所有区间用 V21 scores.boot。support 为各架次开发窗口数。大数组、权重和训练原始日志留本机。
