# P1-S02-T05-R01 复现与核验

[中文报告](report_zh.md) · [配置](config.json) · [折定标、初始化与九条采样流](lock.json) · [成员](members.csv) · [T04](../mission_p1_s02_t04/README.md)

仅在具备项目 Git 对象、T01 验证过的 Mission V25 train、T01 的 F/W 折预测、T03 和 T04 原件的服务器使用。T03 的 base 按 [T03 说明](../mission_p1_s02_t03/README.md) 布置。T01 数据引用 e143e8baaee98d52b9a623e4416b35f551479c4c。只读旧资产。下列步骤限全新、另获授权的复现，已有成员不可重训。用项目根、固定解释器，保留断言。

```bash
set -e
P=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
D=experiments/mission_p1_s02_t05
O=outputs/mission-p1-s02-t05
B=3d46f1e1891f33192b3649e963039b5fbac7fc4c
export PYTHONPATH=$D:$O/base PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=$O/mpl
mkdir "$O" && mkdir "$O/base"
git archive "$B" experiments/mission_p1_s02_t03/{common.py,config.json,lock.json,members.csv} | tar -x --strip-components=2 -C "$O/base"
$P "$D/check.py"
$P "$D/paths_check.py"
$P "$D/verify.py" frozen
$P "$D/legacy.py"
$P "$D/train.py" 0
$P "$D/evaluate.py" score
$P "$D/evaluate.py" bench
taskset -c 11 $P "$D/evaluate.py" cpu
$P "$D/report.py"
$P "$D/verify.py" final
```

- check.py 核对训练日键序、尺度、T03 采样与 BR 重评分、J/Add 原初始化、损失、有限梯度、全提前量前缀、延迟和未来实测哨兵。paths_check.py 核对保持驱动、错位、起报排除、十节点插值、分离时钟以及 G 到 J 的非零映射。verify.py frozen 对照 T04 固定逐日表和同形公共层。legacy.py 只核对 T01 指定的 W、F 折预测与摘要，按原种子对重算 WW，复核两种支持集的全部 T01 汇总。
- train.py 可在同一前台作业组按空闲卡启动多个进程，flock 领取各自成员。每 400 步原子替换本成员 state.pt，保存网络、优化器、CPU/GPU 随机状态、step、offset、耗时与记录。确定性 PCG64 流按折种重建并校验摘要。工程中断仅从原有效断点继续，done.json 跳过，fault.pt 须停查。图捕获没有优化器更新，逐参数比对普通反向，正式更新用图外 fused AdamW。固定末步。旧 BR、J、Add 等无训练入口。
- members.csv 的 init 为整个初始模型摘要，common_init 为构造时原 BR 摘要。逐轴为更新平均标准化损失贡献，near/mid/far 为末 400 步未加权标准化 MSE。seconds 含准备与存盘，ms、wps、MiB 按批量列出，分阶段剔除首个 400 步块。MiB 为进程内 PyTorch 最大已分配显存。cost.csv 固定折 0 种子 17，CPU 单线程绑核 11，GPU 同步，分别预热 10 次、计时 100 次，单位 ms。features 包括在线定标应用、需要的历史拟合、P2、设备传输、特征构造，network 包括读出与还原单位，total 独立计时。不含文件和输出回传。128 为整批。mac.csv 的线性层与因果卷积按每个权重每个输出位置一次乘加，含直接跳接和 Add 逐轴修正。Add 另计整批一次的十节点插值。未折算偏置、激活、残差相加、旋转、SVD、时钟和传输。
- 本地 dense.npy 按 T01 折内密集键序，TS 取相应掩码。HR/RH/HH、rot/common 仅 TS。旧 RR、四角直接复用。daily_TS、daily_dense、daily_paths 为逐日种子原量 MSE，前两表含新六臂和旧 F、W、WW，原九臂沿用 T04 同名表，路径逐日表保留分段、端点、边界与分解，WW 的 seed 为种子对。路径中后缀 _diff 为输出差的平方风险，interaction 为输出交互的平方风险。curves.csv 全取根。mean2、centered 分别为远段逐窗均值误差平方和去均值 MSE 对应的行。
- pairs.csv.gz、groups.csv.gz 给 6 个边界、两段近端分解、三段、全程、端点和远段分解的同步日期重抽、逐日、三折、三种子和固定预测删日。steps.csv.gz 另列配置主比较逐步结果。TS 为 RR，dense 为密集变化，HR 等为同条件比较。分解变化用 MSE 百分比，其他用 RMSE 百分比。int_J、int_Add 为损失交互的绝对 MSE 差，candidate_mse 在这两行表示交互。paths.csv.gz 为输出变化 RMS 和风险绝对差，split 表示分离 J 时钟。交互按双切换减两单切换加正常先计算，再对输出差取 RMS。
- guard.csv 按各参照计算百分比和非负最小容差。protection.csv 对八项取最大。selection.csv 分别按小预算上限、宽预算上限、仅两个大模型和旧标尺列出四格落后及最大值。区间在每次同步日期重抽内重算参照或各格最优。旧标尺不参与推荐。
