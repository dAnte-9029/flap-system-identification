# Mission V26 复现与查表

[预设方案](program.md) · [中文报告](report_zh.md)。父版本为 93ac42a49c1e39f7174ec5f0c4392347a4dc6492，任务来自只读 handoff/mission-v26 的 0dbd654e122d5d6d54c304c95bffee5b3e4391a3。仅使用完整训练与 new_mission 开发。V25 只提供代码核验思路。

在 experiments/mission_matched_phase_v26 运行。依赖本检出的 mission_output/archive、同级工作树 mission-cross-date-v9 的网格、mission-model-finalization-v20 的 Wide、mission-harmonic-history-v21 的 S24/F、mission-time-sharing-v23 的 F4 和 mission-boundary-propagation-v24 的 S4。来源表相对工作树父目录。沿用旧模块导入时可能创建空 local 目录，新实验缓存仅写入本目录 local。

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P="$HOME/anaconda3/envs/flap-train-gpu/bin/python"
"$P" align26.py
CUDA_VISIBLE_DEVICES=0 "$P" train26.py debug
bash launch.sh
bash run_analysis.sh
"$P" replay26.py >local/replay.log
"$P" phase26.py phase
"$P" phase26.py cost
"$P" collect26.py
"$P" plots26.py
```

仅启动一个双卡队列。已具备完整 12 份权重、预测和初值核验则跳过 debug 和 launch。中断时重跑 launch，沿用 fit21 每 1600 步断点与占用检查，恢复 Adam、范数及进度，完成成员跳过。遇到只有最终权重的情况会阻止覆盖。重放核验逐成员缓存于 local/*.check.csv，若权重或实现变化须在新目录重建。实际执行中重放和训练并行，replay26.py queue 可等待预测落盘，指定模型名仅处理请求的成员。

- environment.txt 依次列 Python、PyTorch、NumPy、pandas、matplotlib 版本及实际导入。硬件 i9-14900K，双 RTX 4090，驱动 580.173.02。GPU 0 静态组，GPU 1 旋转组，启动时核对 UUID。sources 给出模型与样本、五元键及统计时钟指纹。alignment 为旧开发对账。support 的 flight 编号按开发原架次标识排序，匿名编号保留原抽样顺序。
- initial 验证每成员原模板、补零、初始化及非零探针。psi_effect 为相同读出屏蔽末八列时输出最大变化，psi_grad 为末八列权重的探针梯度最大值。artifacts 为归档指纹、恢复起点、总步数与新权重范数，learning 每 800 步记录损失、两组梯度和裁剪、新列裁剪前梯度。phase、replay、independent 为相位与逆变换、重放与读出、物理评分核验。cost 是单线程单窗完整预测，热身 10 次后 100 次的中位与 p95。
- means 和 energy 是固定时间、整拍宏均值。effects 与 beats 为两类配对表。groups 保留模型×种子×日期×架次原值，members 为种子宏均值，flight/date/seed 是有符号配对差，omit 的日期为被删除的日期。主表 flights/dates/seeds 为严格正值数。primary、harmonics 是便于查阅的子表。coverage 给出拍长、节点、条件数、能量闭合、越门拍数占比和平均越门时长比例。
- 数字时段为单一提前量 ms，near 为 20–200，all 为 20–1000。姿态、闭合 rad，速度 m/s，角速 rad/s，位置 m，inc 为相邻增量误差，p2/q2 与分拍为 (rad/s)²。sync 是一二倍频联合贡献，line2 含均值与线性趋势。J_diff 为 J_old−J_matched，L_static 和 L_rotated 为新组四套减 24 套。所有区间由 V22 contrast 调用 V21 scores.boot。
