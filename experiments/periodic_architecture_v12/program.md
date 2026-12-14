# Phase XII 复现与结果索引

起点为 `2d5c73aaedc3f0e3326c0230eee63106b085ec15`，父提交为 V11 `0ed939e929ff7f4f9888e0d9c08c0d691be6fb76`。按同级工作树原路径解析 V2、V3、V5、V6、V7 的历史文件。Python 3.11.14，PyTorch 2.7.0+cu128，NumPy 1.26.0，pandas 2.3.3。设备和训练源码见 [基线](results/baseline.csv)、[训练摘要](results/training_code.json) 和 [模型清单](results/models.csv)。结果路径相对于本目录。只核查已交付结果时，保留原机缓存并运行最后一段即可。

## 在没有 V12 输出的独立副本中复现

从工作树根目录进入本目录，按顺序运行。服务器上的本次输出须保留，训练入口拒绝覆盖成员。建议通过持久终端执行整个队列。两个 GPU 进程按原始物理卡调度，勿重排 CUDA 设备。

```bash
cd experiments/periodic_architecture_v12
p=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p cache logs results paper
"$p" -u run.py native
"$p" scope.py check
"$p" scope.py native
"$p" -u run.py e12
"$p" -u run.py audit
"$p" -m pytest -p no:cacheprovider -q test_phase.py
"$p" -u run.py train
"$p" -u run.py inventory
"$p" -u run.py predict
"$p" -u run.py matrix
"$p" independent.py development
```

确认 [E12 归档核验](results/e12_check.md) 与实际复现一致后才能训练。开发结果经核验后，将实际开发报告保存在 results/development.md。冻结记录同时约束代码、超参数、切点、清单和开发比较结果。以下历史补充命令仅适用于未做过补充的新复现。本次已完成的结果不得重复推理。统计阶段单独从本地缓存读取，未为任何对照重选权重。

```bash
"$p" run.py freeze
"$p" scope.py supplement
"$p" run.py matrix historical_holdout
"$p" independent.py historical_holdout
"$p" figures.py
"$p" release.py evidence
```

在交付工作树中复核，无需重新训练或在历史投影推理。

```bash
"$p" -m pytest -p no:cacheprovider -q test_phase.py
"$p" release.py verify
```

## 来源和隔离

- [配置](research.yaml) 对齐 V11。调用 V11 的 roster、resolve 核对 velocity_rate_multistep_v1 注册清单和来源，含 9 份分区投影的摘要、航次、测点键、时间、权重、预测和归一化。按 V9 的逐日志 FLAP_RATIO 使用历史机械相位，绝对零点不跨日志共享。canonical 仅核对注册元数据。每个人群的 inputs.json 保存来源，windows.parquet 保存逐窗 ID、航次、trace、分段、时间和样点边界。
- [scope.py](scope.py) 原样调用 V11 的 Landlock 规则和未授权读取负对照。历史只允许既有名单 28 航次和受限缓存。V6 历史投影路径沿用了原分区名，完整容器路径不在白名单内。父文件摘要来自注册清单。E12 和冻结补充各自检查读取范围。未打开或哈希封存样本。
- [训练数据](results/data.json) 逐项比对 V3 input_hashes.csv 中使用的 V2 缓存、V3 扩展和统计量。94 个主采样训练航次中 d1263c4d…:1 在 V2 记录为零合格窗。保持 93 航次 10,383 窗，验证 27 航次 2,851 窗。以训练历史按前两维合并求双精度均值与标准差，标准差下限 .05，转为 FP32 后逐值核对冻结向量。验证历史与控制逐值匹配原生缓存。
- [preflight.py](preflight.py) 依原训练版本比较实现和调度，按原 GPU UUID 重放所有九个基线的开发预测。V3、V7 的首次随机权重和每批索引通过同版本、同种子、同设备和相同初始化调用顺序重建。旧档没有每次更新的原始索引轨迹。每个新成员实际批次按 epoch 把补足后的 int64 索引串接计算 SHA256，对照 [initial.csv](results/initial.csv) 的重建值。共享 cell、增量头和全部初值、首步输出各有摘要。
- [variants.py](variants.py) 先构造原模型再复制，展平编码器使用隔离的 CPU 随机流，种子加 12000。R 和 F 保留全部 21 行输入。C 每步调用同一个门控单元，输入当前预测状态、记录控制和 m0，输出 h 进入原增量头，保持 m0 的计算图。LSTM 同时保留初始 h、c。无未来实测状态输入。
- [training.py](training.py) 在单独进程直接运行 V3 fit，仅对构造器、输出路径和索引记录作本进程适配。AdamW fused、权重衰减 .0001、范数裁剪 5，batch 256。48、80、112、144 轮结束的四段学习率为 .001、.0003、.0001、.00003。每轮补首 113 个索引至 41 批。原生线性插值，三个速度轴与三个角速度轴各自在本时钟按尺度归一化后等权，两个时钟各半。选验证航次等权最小值，平局取最早。训练用原 high 精度设置。部署按冻结预测路径使用 highest、FP32 和 256 窗批次。[evaluate12.py](evaluate12.py) 复算全部 27 个成员入选与第 144 轮开发损失。曲线和末 16 轮分半中位数不用于改预算。

## 分析字段

- [projection.py](projection.py) 先在原生时钟插值，复用因果整拍积分，再按 E7 screen 的完整拍精确取点，独立 QR 求投影，检查正交及方差恒等式。全窗 full 与合格拍 total 均取 RAW 的 MSE。分量依次为拍均、窗内共有三阶拟合、逐拍三阶相对共有拟合的变化、可辨识高阶增量、剩余。交叉项为两倍乘积。E7 单精度 B 系数保存前另用原最小二乘解检查双精度一致性。
- [coefficients.py](coefficients.py) 将 B 余弦、正弦系数组成复数，取相位差最短弧的绝对角度。phase_weighted 为两倍幅值乘积减两倍复内积实部，和 amplitude_sq 相加得到 complex_mse。变化误差仅连接同一窗口连续翼拍。相位一致性为每窗单位相量均值的模。按开发实测同轴同阶的拍次分位点切三组，另报低于第 5 百分位的比例。该分位点可能仍很大，例如 q 二阶为 .335 rad/s，故另用开发实测中位值的 5% 描述近零。两个阈值都不剔除样本。strata 中 q05、median、q95 是各窗分位数的航次等权汇总，beats、windows 是覆盖航次内平均计数，原始计数见 strata_flight。分层按有该层的窗及航次统计。
- [paired.py](paired.py) 按航次 ID 排序，固定种子 17 生成 10,000 行有放回整航次索引。各比较共享索引。逐项区间为分位数。同步区间取每副本族内最大绝对标准化中心偏差的 95% 分位数，标准差用 ddof=1。各人群分别计算。same 为严格同号航次数，loo 为删除单航次范围，date 列按日期分组，min_flight、max_flight 为极端航次。估计不覆盖种子或未来日期的不确定性。
- 低高组为航次内同轴排序两端各 floor(n/3) 窗。每种子先取自然对数比或直接差，再平均。偏相关对航次内平均秩标准化，航次等权累计二阶矩，每副本重新残差化。conditioning 中记录各航次预测变量秩矩阵条件数与零方差计数，条件数大于 100 作描述标记。E12 的 candidate 是 MLP，E14 是 FU 或 RC，reference 均为 RU。P 采用无调整、五项调整、再加固定 RMS 和稳定性三种设定。稳定性辅助分析在五项之外控制 P，水平特征去掉作为解释量的拍均极差。
- [e14.py](e14.py) 正值表示减号左侧误差较大。主族分别为直接对照 16 项、交互 8 项、固定项高减低 P 对数代价 8 项。原单位差、反条件简单效应、稳定性和逐阶误差用逐项区间。主族数据见 primary.csv，所有指标的十种差值见 contrasts.parquet。flight_seed 和 harmonics_flight 保留逐航次逐种子值。matrix_scores.npy 的维度为窗口、六轴、predictions.csv 顺序的成员和 full、total、五项、十个按组合顺序排列的交叉项。matrix_coeff.npy 按 matrix_keys 排列，维度为拍次、阶、余弦和正弦、真值及成员、时钟内三轴。
- [independent.py](independent.py) 从窗口数组显式选取重抽航次并在每副本重建主对比，独立用精度矩阵复核探索性偏相关，另算分量比值、全部入选 RMSE 和三族同步区间。V11 预测容差为 atol .0002、rtol .0001，原生指标为 .00002、.0005，恒等式上限 1e−10。

## 本次运行中的修复

1. 独立 QR 与原最小二乘求解的双精度结果一致，直接转 FP32 后开发的一千多万个系数中一个相差 1.164×10⁻¹⁰。保留 QR 对能量的独立核查，用原最小二乘解序列化系数，通过原阈值。首次汇总时 pandas 三级索引只给两级导致打印中断，改用按字段筛选后重新汇总。[系数检查](logs/coeff.log) · [汇总检查](logs/e12.log) · [复核](logs/e12_details.log)
2. 前台训练进程收到 SIGTERM，退出码 143。种子 17、29 的 12 个成员已完成。种子 43 的两个 FU 使用 [recover.py](recover.py) 从 V3 resume.pt 恢复，包括权重、优化器、生成器和此前曲线。GRU 恢复第 16 轮，LSTM 第 64 轮。恢复前已记录到的最佳轮分别为 28、66，两次同轮开发损失相差 2.1413×10⁻⁴、3.5763×10⁻⁷，符合原生容差，训练轨迹没有逐位重现。两个入选轮都晚于恢复轮。每次最多丢弃一个 16 轮保存间隔，两次总计最多 1,312 次未保留更新，准确次数未知。保留轨迹每个 5,904 次，没有增加模型或用于选模的轮次。后续改用持久终端执行 [当次恢复脚本](resume.sh)。该脚本只用于这次中断记录，正常复现直接使用 train。详见 [GRU](results/gru_FU_43_resume.json) 与 [LSTM](results/lstm_FU_43_resume.json)。
