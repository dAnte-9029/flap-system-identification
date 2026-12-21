# Mission V25 复现与查表

[预设方案](program.md) · [中文报告](report_zh.md)。基线 research/mission-boundary-propagation-v24 的 24e126b8bca5eb39728625c0ab2b39ee0cb4200c。只读任务来自 handoff/mission-v25 的 9c9cfd0be7312be1c4e3139d08ce96b97b45d4b1。

在 experiments/mission_propagation_cross_date_v25 运行。需同级工作树 mission-harmonic-history-v21 的 local、mission-model-finalization-v20 的 wide 折权重和预测、mission-cross-date-v9 的网格及本检出的 mission_output/archive。旧代码导入可能在当前检出的旧实验目录创建空 local 目录。仅 V25/local 写入新训练结果和中间数据，旧组文件只读。V21 与 V24 旧训练入口不参与运行。

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
"$P" preflight.py
CUDA_VISIBLE_DEVICES=0 "$P" train25.py debug
bash launch.sh
"$P" replay25.py old >local/replay_old.log
"$P" replay25.py new >local/replay_new.log
"$P" analysis25.py effects >local/effects.log
"$P" analysis25.py beats >local/beats.log
"$P" verify25.py >local/verify.log
"$P" collect25.py
"$P" plots25.py
```

- 双 RTX 4090，驱动 580.173.02，i9-14900K，软件版本、UUID 和实际导入见 environment.txt。仅启动一个队列。已具备全部本轮成员和初值核验时跳过 debug 和 launch。中断时重跑 launch，沿用 fit21 每 1600 步检查点、Adam 状态及分组梯度记录，已完成权重与预测自动跳过。若存在最终权重但缺预测会阻止重训。重放逐成员核验缓存在 local/*.check.csv，修改权重或核验代码后应在新目录复现。实际运行中重放与训练并行，replay25.py queue 等待相应预测落盘。
- sources 及 contract 记录旧文件、原序及拟合和评价子序列指纹。support 为逐折日期架次窗数，alignment 为 V21 三层对账。initial 记录初始张量和采样，debug_steps 单列。artifacts 为新增组文件 SHA、步数、恢复起点、时间与 GPU。learning 每 800 步一行，base/local 为裁剪前范数和次数。replay 记录全窗物理预测、尾段、50 个参考截点、独立解码及 Bernstein 核验，independent 为各成员跨架次时段的物理评分最大差。coverage 为逐折节拍支持和独立最小二乘误差。
- means、energy 分别为固定时间与实测翼拍的六组宏均值。effects、beats 的 groups 是逐架次种子原值，members 是种子宏均值，flight、date、seed、fold 是对应层级的有符号配对差，omit_date、omit_fold 是剔除该单位后的日期等权均值。主文件的 flights、dates、seeds 是严格正值个数，primary 是便于查阅的子表。development_reference 仅来自 V24 开发归档，未参与折外统计。
- 时间表中数字是单点毫秒，near 为 20–200，all 为 20–1000。速度 m/s，角速 rad/s，姿态与闭合 rad，位置 m，inc 为相邻增量误差，p2/q2 和节拍表用 (rad/s)²。A、static、total 均按前者减后者表示改善，L 是压缩代价。拍表 sync 是一二倍频联合贡献，line2 包括均值与线性趋势。crossing_fraction 表示拍末越过 500 ms 的窗口比例，off_fraction 为平均关门时长占拍长比例。
