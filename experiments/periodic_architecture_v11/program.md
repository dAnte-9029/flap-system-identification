# Phase XI 复现

在与 V2–V9 同级的独立 V11 工作树中，从仓库根目录进入本目录。代码基线为 d330d931f6cf9d70b7a2ad243c773d7757b56e39。保留 V6 已构建的两个范围受限缓存、V3/V7 等原权重路径、V6/V7 预测、V8/V9 结果和原 CUDA 设备映射。无需原始样本容器。全部产物写在 V11。以下为通过核验的命令，日志保存在 [logs](logs/)。

```bash
cd experiments/periodic_architecture_v11
p=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$p" -m pytest -q test_phase.py
"$p" run.py --stage archive
"$p" run.py --stage smoke
"$p" run.py --stage full --population development
"$p" -c 'from verify import validate; print(validate("development"))'
"$p" scoped_replay.py --check
"$p" -B scoped_replay.py
"$p" run.py --stage report
"$p" verify.py
```

历史留出通过 scoped_replay.py 调用 `run.py --stage full --population historical_holdout`。入口在 Linux x86-64 Landlock ABI 1 及以上、可用两张原 GPU 时运行，先校验 V6 名单摘要及投影来源，设置读取白名单，以拒绝读取未授权的根目录 AGENTS.md 作为负对照。原生和 canonical 数据目录仅允许读取三个 JSON 元数据。V6 缓存沿用了 test 的分区名，输入为先前已抽取的 28 航次投影。逐个匹配 V9 的九份投影 SHA256 后才读取其航次字段。父文件摘要来自注册清单，未打开或哈希完整测试文件。旧 V6 的全容器校验和重建入口均不调用。

## 执行与身份

- [research.yaml](research.yaml) 固定设计。[archive.py](archive.py) 只读已发布表及注册元数据。V8 全窗和 V9 合格拍用航次、种子、模型、轴精确配对。E9 的十对模型方向固定，水平轴的循环网络对 MLP 取循环网络减 MLP。其余按 mlp、gru、lstm、tcn、transformer 顺序前减后。总差区间跨零时 signed_fraction 留空。
- [inputs.py](inputs.py) 先核对名单与 V9 数据身份，再用 V8 的成员和路径接口核对权重、归一化向量、预测摘要、窗口、时钟及所有历史运动行。V7 补充成员的归一化按 V8 方法核对相同模型、臂、种子的历史归一化记录。原始缓存形状为历史 21×16、起点 6、控制 100×4。窗口表保留 segment_id、源样点键、trace、decision_us 及两个时钟的支持数。原始输入位置及摘要见每个人群的 inputs.json，数据族的相位差异见报告末节。
- [execute.py](execute.py) 每个 GPU 一个进程，按原 UUID、FP32、256 窗批次推理，冒烟为五个种子 17 成员同窗。全量先核对冒烟的代码与配置，历史留出再核对开发全量的冻结记录。成员断点按 inputs.json 序列化摘要分目录，签名含配置、代码、依赖版本、权重、预测、投影、窗口、原生轨迹及缓存。复用前检查成员记录与 NPZ 摘要。每个人群的 run.json 是运行清单，含相对路径、摘要、耗时、数值误差、观测范围和同步临界值。正式结果以 run.json 所列文件为准。未提交 cache/。
- [infer.py](infer.py) 使用原始预测器，LL、AA 各自维护记忆，AL、LA 对更新前的记忆只读调用并丢弃返回缓存。冻结实现的 step 均返回新状态或保留不变的 MLP 编码，测试以两条独立无交叉调用的轨迹逐值检查无污染。原始网络的 0.1 倍增量只乘 scale，再统一转到物理空间双精度累加。原生区间为左开右闭。E10 与 V8 一致，先求 FP32 端点差再乘双精度时间权重。E11 恒等式用同一组双精度物理增量。
- [analysis_xi.py](analysis_xi.py) 按 E7 screen 的窗口、时钟、周期和点数取回原生样点，复用 V8 的因果积分与 E7 无截距三阶投影。线性投影直接作用于预测和实测拍内分量之差，原样结果与 E7 逐航次比对。四种移位独立计算与真实目标的误差。水平干预仅做 25%，q 与 vD 另做 10%。
- [core.py](core.py) 对同一人群按航次 ID 排序，以相同种子生成同一组 2,000 次抽样。每次抽取完整航次，配对保留所有模型、处理及三个种子。逐项区间取 2.5% 与 97.5% 分位数。同步区间用重抽标准差（ddof=1）标准化中心化偏差，取族内最大绝对值的 95% 分位数乘各项标准差。零方差单列，两个主族均无零方差。[verify.py](verify.py) 另用显式索引逐项重算主比较、同向计数、逐航次删除与同步区间，检查缓存摘要、全轴覆盖、恒等式、PDF 与修改范围。
- [report.py](report.py) 从轻量结果重建证据表、干预区间表及两张图。中文解释由研究者按配对结果撰写，见 [report_zh.md](report_zh.md)。只复核图表时无需加载模型或本地大数组。完整 verify.py 另需 run.json 中的本地缓存及 pdfimages。

## 结果索引

每个人群对应 results/development 或 results/historical_holdout。CSV 和 Parquet 中 ref 减 other，other 为 self 时给模型自身值。estimate 是点估计，lo、hi 为逐项区间，sim_lo、sim_hi 仅用于主族。same 为与估计严格同号的航次数，n 为航次数，loo_min、loo_max 为逐航次删除范围，seed17、seed29、seed43 为配对种子结果。每个实验的 flight_seed 表保留构造对比所需的全部成员值。航次和窗口键只在各自人群内解释。

|文件|内容|
|---|---|
|archive.json、support.csv、windows.parquet|归档来源、闭合误差、全窗和合格拍支持、窗口与样点键|
|e9_flight_seed.parquet、e9_pairs.csv、e9_directions.csv、e9_ranks.csv|逐成员 L/A 和 E7 全部带符号项、十对差与反转、Table III|
|history.csv、e10_flight_seed.parquet、e10_effects.csv|等幅诊断、各移位误差及处理效应。period 为 full、四个分段或 fixed。fixed 为合格拍固定谐波，未安排的错位或剂量字段留空|
|e11_flight_seed.parquet、e11_all.parquet、e11_modes.csv|节点对角与交叉项、原生反馈项及顺序分解、十对差与三模式排名。nodes 是前缀平均，last 是末点，step 是增量，sq 是均方，signed 是累加插值后与 eA+eS 的乘积均值。first、last 在路径名中指先替换或后替换|
|excursions.csv|按成员及轴统计 S 越界的窗口数、首次时间、最大越界量及对应窗。没有越界时首次时间留空|
|本地成员 NPZ、fixed.npy、history.npz|按 windows.parquet 行号排列。成员原样和处理误差的第 2 维依次为全窗和四个分段。固定项维度为窗口、成员、原样/q/vD、六轴，成员顺序沿用 V8 members 中的 C1 长监督行。history.npz 的 columns 记录诊断字段|

## 失败和修复

1. [输入检查](logs/input.log) 首次假定补充表也有 history、initial 和 target 三列。V7 只记臂标识，按原 V3 映射和 V7 起点规则核查，并以逐值预测回归确认。
2. [CPU 冒烟](logs/smoke_cpu_failed.log) 的 LSTM 超过原阈值。恢复 V6/V7 的实际 GPU UUID、批次和计算路径后，五网络通过。[最终冒烟](logs/smoke.log)
3. [开发初次运行](logs/development_interpolation_v1.log) 的自主轨迹与归档完全相同，另加的 E10 基线检查发现最大差 1.17×10⁻¹⁰，略超 10⁻¹⁰。原因是插值前将两端都转成双精度。恢复 V8 先求端点差的顺序，保留阈值，重跑冒烟和开发全量。[初次核验](logs/check_dev_v1_failed.log) · [通过记录](logs/check_dev.log)
4. 历史留出的直接 GPU 命令因旧分区名触发自动审批拒绝，未执行。随后增加内核读取白名单，负对照通过，使用受限入口完成复核。[隔离测试](logs/fence.log) · [历史运行](logs/historical_holdout.log)
