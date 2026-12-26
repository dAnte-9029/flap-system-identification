# P1-S02-T03-R01 复现与核查

[中文报告](report_zh.md) · [方案](config.json) · [训练侧摘要](lock.json) · [T02 方法与原作](../mission_p1_s02_t02/report_zh.md) · [T01 数据与评分](../mission_p1_s02_t01/report_zh.md)

仅供具备 T01 已验 train 资产与科研对象的项目根使用。固定 Python 3.11，torch 2.7.0+cu128，两张 RTX 4090。不开 -O。原运行保存在服务器 outputs/mission-p1-s02-t03。以下为新环境复现顺序，已有结果勿重复执行。base 仅缓存父版的项目接口和实现，synthetic.json 仅满足导入，prepare 始终显式传真实配置。T01 Mission 初始化的历史拟合输出不进入网络或监督。

```bash
set -e
P=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
D=experiments/mission_p1_s02_t03
O=outputs/mission-p1-s02-t03
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir "$O"
mkdir "$O/base"
for f in t01/{config.json,interface.py,score.py} t02/{models.py,poem.py,synthetic.json}; do
  git show ca8dbd5224c3af32a42e6aafce78bfd0f2ecae26:experiments/mission_p1_s02_"$f" > "$O/base/${f#*/}"
done
$P $D/common.py
$P $D/train.py 0 >"$O/gpu0.log" 2>&1 & a=$!
$P $D/train.py 1 >"$O/gpu1.log" 2>&1 & b=$!
wait "$a"
wait "$b"
$P $D/evaluate.py 0
$P $D/evaluate.py 1
$P $D/evaluate.py bench
$P $D/report.py
$P $D/decompose.py
```

common.py 对照 T01 逐格记录及保持、改变推力后缀、检查直接及延迟支路生效格、未来观测哨兵、同随机流训练和推理前缀、梯度、POEM 推理一致性。锁文件首次生成，复核时逐值比对。train.py 捕获每种批量前向、反向和裁剪，重放对照普通路径的损失分项、范数与每个参数梯度，恢复随机流后才更新。优化器在图外。采样流与参数及 dropout 分离。并行进程用成员文件锁竞争领取，不共享模型。

本地 模型-折-种子/state.pt 每 400 步原子替换，含模型、AdamW、更新与抽样游标、随机状态、逐步损失与分段、裁剪前范数、保护计数和分块计时。CPU 随机仅用于初始化，后续随机来自 CUDA 和固定索引。仅工程中断可在原输出上重启对应 train.py，跳过 done.json，按同成员断点恢复。fault.pt 须先诊断。dense.npy 按 T01 折内 dense 键序，TS 取其中 sel。flat.npy、held.npy 各按 TS 键序。scores.npz 是日期排序后的风险和矩。逐窗文件和日志不入 Git。

## 表格

- members.csv 逐成员秒数包含准备、图检查与存盘。ms、wps、MiB 按批量后缀区分，稳态去掉各阶段首 400 步，MiB 为 torch 峰值分配。loss 为全程均值，final400 与 near/mid/far 为末 400 步均值。guard 按样本×6×26 计，评估另列。first_diff 为保持与记录首步最大绝对差。
- daily.csv.gz 各支持、种子、日、步或段的 MSE。curves.csv 对日及种子平均后开根。mean2 和 centered 对应远段均值项和去均值项的平方根。far.csv 保留平方量和带符号预测减真值、窗内去均值后的真值和预测 RMS、协方差及归一化相关。
- pairs.csv 为主 TS 配对，groups.csv.gz 逐日、删日、折及种子。pct 负为候选更好。seed17.csv 单种子独列。legacy.csv 取自 T01 已发布汇总。perturb.csv 的 output_rms 为与原预测的均方根差，pct 为误差变化百分比。
- cost.csv 单位 ms，分别预热 10 次、同步测 100 次，CPU 单线程或 GPU 0。features 为 CPU 双精度 P2 及标准化到设备 FP32，network 包括恢复量纲，total 从内存到设备输出，无文件和回传。selection.csv 的 threshold 是同时满足四格的最小百分比容差，pareto5 加入单窗端到端 P95。
- far_steps.csv.gz 在各远段时刻保留窗均误差与去均值误差的交叉项 cross，逐格 MSE = mean2 + centered + cross。交叉项在整个远段平均为零。
