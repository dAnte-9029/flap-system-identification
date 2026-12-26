# P1-S02-T04-R01 复现

[研究报告](report_zh.md) · [配置](config.json) · [折统计与采样](lock.json) · [T03](../mission_p1_s02_t03/README.md) · [T01](../mission_p1_s02_t01/README.md)

只在具有原项目 Git 对象、T01 已验 Mission train、T03 本地原件的环境使用。项目根运行，保留断言。父版 4087c84bbad2c4f2d55b70c52d48b50133e8b88f 的 T03 common 和 config 直接导入，outputs/mission-p1-s02-t03/base 中 T01 interface、score、config 与 T02 models、poem、synthetic 按 T03 README 布置，原件均只读。科研清单 e143e8baaee98d52b9a623e4416b35f551479c4c。只读 train，禁止用其他版本补件。

以下适用于全新授权复现环境。已有结果不要重复启动。实际检查先于训练，GPU 进程按可用资源调度。脚本不依赖后台服务。

```bash
set -e
P=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
D=experiments/mission_p1_s02_t04
O=outputs/mission-p1-s02-t04
export PYTHONPATH=$D:experiments/mission_p1_s02_t03
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=$O/mpl
mkdir "$O"
$P "$D/check.py"
$P "$D/paths_check.py"
$P "$D/train.py" 0
$P "$D/evaluate.py" score
$P "$D/evaluate.py" bench
taskset -c 11 $P "$D/evaluate.py" cpu
$P "$D/report.py"
```

- check.py 复核 T01 键序、T03 定标、九组初始化与采样、BR 评分重算、损失独立算例、所有提前量的训练和推理前缀、有限梯度与未来哨兵。新列或节点在测试副本中另赋非零值以检查通路。paths_check.py 补查混合条件、错格、尺度、起报排除及插值。后者在本次正式混合评价前运行。
- train.py 从 T03 同种子 BR 开始构造，图捕获前后核对损失、范数与逐参数梯度，图外 fused AdamW。多个前台进程可传入不同或相同可用卡号，共用 flock 领取成员。每 400 步原子保存到本地 模型-折-种子/state.pt，含模型、优化器、CPU 和 GPU 随机状态、step、offset、计时和逐步记录。仅工程中断后恢复原成员，遇 fault.pt 先停查。done.json 标记完成。已完成成员跳过。
- 训练前预计算历史拟合和时钟，推理成本从内存历史、参考开始，在线重做相应计算。cost.csv 在折 0 种子 17，10 次预热、100 次同步，单位 ms，50 和 95 表示分位数，批量为整批。features 含 CPU 定标、所需历史拟合、P2、设备传送和表示，network 含还原量纲，total 整体另计，无文件和输出回传。
- members.csv 的 BR 为原训练记录，新增成员 vx 至 r 是逐更新平均的加权损失贡献，六项和等于 loss。near、mid、far 为末 400 步未加权标准化 MSE，clipped 为裁剪率。seconds 包含准备、图检查和存盘，成员并发时加和与墙钟不同。BR 原件没有逐轴训练分项。
- 本地 dense.npy 按 T01 折内密集留出键序，TS 取对应布尔掩码。BR 引用 T03 dense.npy 与 held.npy。HR、RH、HH 文件按 TS 键序。scores.npz 含按日充分统计。R 表示记录，H 延拓起报参考，首字母表示直接参考，次字母表示 P2 驱动。
- daily_TS 和 daily_dense 为各日种子 MSE。curves.csv 含逐步、三段、全程和端点 RMSE，mean2、centered 两行也已开根。pairs.csv 和 groups.csv.gz 按 metric 区分 RMSE 相对百分比、分解 MSE 相对百分比和交互绝对 MSE。交互为 J − BRH − BRL + BR，负值表示联合风险低于两项改善线性叠加的预期。
- paths.csv.gz 的 output_rms 为相对 RR 的输出差 RMS，delta_mse 为风险差。interaction 行分别先对预测和风险计算 HH − HR − RH + RR，再对预测差计算 RMS。guard.csv 为相对 BR 的变化百分比，分解用 MSE，其余用 RMSE。protection.csv 联合保护近段六轴和远段 q、vD 去均值项。selection.csv 为相对九臂各格最优的百分比差，threshold 为四格最大值，pareto5 加入单窗 GPU 总耗时 P95。
