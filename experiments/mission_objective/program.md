# 第八轮 Mission 预测比较
以 7884522 为起点。保持既有训练和开发窗口、26 行历史、50 步计划和预测相位协议。独立因素比较先于组合训练。所有日程保留原前 1,600 步。
- A 检验水平轴尺度掩盖可学习的平移误差。L1、L2 均从头训练三候选和三种子，L0/S0 复用归档。若水平与位置获益却伴随 vD 或角运动退化，则报告折中。比较训练窗口全 76 行局部速度去两轴各自均值后的共同 RMS，同原尺度的统计支持一致。
- B 从原 1,600 步检查点配对恢复，单独改变后半程日程。以相同步数和相同种子检查速度退化是否消失、角速度能否继续改善。
- 综合阶段锁定一个非原损失和一个低学习率日程，保留原设置对照。损失优先选速度、位置改善且角速度及 vD 损失较小者。日程偏好能保留 1,600 步速度并保持角速度的方案。若没有全轴优势，保留折中并明确比较条件。每个完整训练为 3,200 步，3 种子，每 400 步评价。
- C 比较相同原生区间的保持、时间对齐及诊断滤波，归并同一时间戳的事件覆盖。训练阈值与事件分类器只拟合训练架次。若高频失真或风险区分度不能跨架次维持，不引入尖峰动力学模块。
- D 同时训练标准和预测相位版 TCN、Transformer，与已有标准和相位 GRU 同合同、同预测窗口和三种子做横向比较。只在可用输入前缀上卷积或注意力，每种架构做改写未来控制的数值检查。
最终报告使用逐架次 RMSE 等权平均，沿用第七轮两条留一规则、Pareto 比较及统一检查点。重复使用开发架次进行方法开发。

## 复现
使用仓库指定的 Python 和现有九架次 Mission 合同。外部原始 ULog 根目录由前五轮沿用，为 /home/zn/QgcLogs。权重和结果写入 MISSION_V8_OUT，可设置新的空目录，未设置时使用本实验目录。engine.py 每个运行从头或从指定的第七轮检查点启动，拒绝覆盖已完成的同名运行。按固定研究臂一次启动一个阶段，可用 --model 在不同设备分配模型。原训练使用两张 4090，独立模型可并发。

```bash
cd experiments/mission_objective
PY=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MISSION_V8_OUT="$(mktemp -d)"
mkdir -p "$MISSION_V8_OUT/results" "$MISSION_V8_OUT/weights" "$MISSION_V8_OUT/logs"
"$PY" baselines.py
"$PY" objective.py
"$PY" run.py A
"$PY" run.py B
"$PY" replay.py
"$PY" run.py D0
"$PY" sampling.py
"$PY" events.py
"$PY" run.py Dmatched
"$PY" run.py joint
"$PY" run.py C3
taskset -c 8 "$PY" compare.py --final
"$PY" loss_detail.py
"$PY" tables.py
"$PY" contrasts.py
"$PY" figures.py
"$PY" verify.py
```

在本轮目录中不设置 MISSION_V8_OUT，即可用 compare.load_predictor(model,loss,schedule,seed,step) 读取发布的预测器及训练归一化参数。输入为标准化历史 (batch,26,13)、标准化控制计划 (batch,50,3)、起点相位及扑频 (batch,2)，输出为 (batch,50,8) 的物理量。只有训练或复算指标时才需要原始标签。第七轮公共前缀与原始模型的权重使用分支中原有路径；新的权重文件含网络、归一化、Adam、采样器及随机数状态。训练耗时为各运行的实际累计时间，配对续训含继承的前半段耗时。推理耗时在 CPU 固定同一逻辑核、单线程，10 次预热后测试 100 个起点，包含历史编码、所需相位生成和完整 50 步预测。

全网格高通与对齐实验仅用于离线诊断。C2 主指标为阶梯积分的 average precision (AP)。逐帧、去重网格、去重真实事件、窗口含事件四种口径均报告，同时给出按风险峰一对一匹配的报警结果。冻结隐状态提供「加入已有特征」及「仅用隐状态与提前量」两种比较。C3 的突变掩码只参与训练损失。
