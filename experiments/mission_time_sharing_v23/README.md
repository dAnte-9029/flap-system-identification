# Mission V23 复现

从 b15363fd0d8113e8bd586a81c34f01896e07a9a7 派生。进入 experiments/mission_time_sharing_v23，先读 [训练前方案](program.md) 和 [报告](report_zh.md)。按以下顺序在新工作树运行，已有本轮六份完整权重与预测时跳过 debug 和 launch。仅运行一个队列。分析刷新本目录汇总。

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
"$py" align.py
CUDA_VISIBLE_DEVICES=0 "$py" train23.py debug
"$py" basis23.py
bash launch.sh
"$py" basis23.py trained
"$py" analysis23.py
"$py" replay23.py
"$py" verify23.py
"$py" plots23.py
```

## 来源与环境

- 本机 Python 3.11.14、NumPy 1.26.0、pandas 2.3.3、PyTorch 2.7.0+cu128、matplotlib 3.10.3，i9-14900K，双 RTX 4090，驱动 580.173.02。GPU 0 负责 WD4，GPU 1 负责 F4。沿用 V21 的 UUID 检查和独占计算检查，其他计算进程出现时按原逻辑等待或从 1600 步间隔的检查点恢复。
- 从本工作树的固定版本导入 V21/V22 代码及 mission_output/archive。旧模块导入时会在本检出的 V21、V22 目录创建空 local 目录。通过 model23.py 绑定四个同级只读工作树。mission-model-finalization-v20 提供 Wide，mission-harmonic-history-v21 提供 WD/F，mission-history-audit-v22 提供 WH，mission-cross-date-v9 提供选定窗口的日志网格。sources.csv 记录绝对路径、哈希与有序键，initial.csv 记录采样和初值指纹，artifacts.csv 给出新权重与预测哈希。
- 旧组和新组统一用 model23.score。align.py 将已核实的旧组架次评分存于 local/old23.parquet。新权重、训练原始日志及逐窗物理预测使用本目录 local 下的模型名和种子键。train23.py 将 fit21.run 的写入和成员构造绑定至本轮，直接调用旧训练脚本会进入其他实验。

## 结果文件

- means、energy 为六组宏均值。effects 和 beats 分别为固定毫秒和分拍配对表，groups 保留模型×种子×日期×架次原评分，members 为种子宏均值，flight、date、seed 保留对应单位的有符号差。主表 flights、dates、seeds 为严格正值个数。support 给出各架窗数。relative 的值为比率，乘 100 得百分数，difference 单位换算后为百分点。dates 的 omit 列为剔除本行日期后的四日均值。
- coverage 给出有效节点、条件数、闭合及退出覆盖。terms 为冻结门前 D²、H²、2DH、合成能量、两项残差对齐和门后净收益。basis、independent、replay 为独立复核，cost 为单线程时延，learning 为每 800 步平均损失和裁剪前梯度统计。各表正负方向见报告。
