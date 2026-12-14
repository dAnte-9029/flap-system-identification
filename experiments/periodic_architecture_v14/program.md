# Phase XIV 执行和复核

本地起点为 `b0646b1506d2ceee2a419f727355c864c4e2bb10`，父提交为 `bc76f816b34c172f4c7084bad32439348563ed40`。执行源码按文件 SHA-256 冻结在 [verification.json](results/verification.json)，六次训练同时保存加载时的源码摘要。完整提交可在本目录执行 `git log -1 -- .` 查看。[research.yaml](research.yaml) 记录固定设计，入口使用对应的代码常量及 V3、V8、V11、V12 接口。保留同级 V2、V3、V5、V6、V7、V9、V10 和 V10-lite 工作树。V10-lite 固定为 `9ce012b9032e54d0ef58961d9ae027889f41094d`，运行前检查其结果和 analyze.py 未变动。

## 命令

在 V14 工作树根目录使用以下命令。项目 Python 3.11，PyTorch 2.7.0+cu128，原配对的两张 RTX 4090，GPU UUID 见各成员 config.json。原生重放采用 CPU float32、最高矩阵精度，积分和统计用 float64。训练采用原版 high。禁止使用 Python -O。

```bash
cd experiments/periodic_architecture_v14
P=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
$P -Bu run.py preflight
$P -Bu run.py test
$P -Bu run.py train
$P -Bu run.py e19-e21
$P -Bu run.py selection
$P -Bu run.py e20
$P -Bu run.py history
$P -Bu run.py statistics
$P -Bu run.py verify
$P -Bu run.py paper
$P -Bu run.py release
```

`all` 顺序调用以上阶段。实际执行时用 `$P -Bu base14.py` 完成 preflight 和 E18 复算，`$P -Bu loss14.py` 构造积分算子并单测。分别用 `$P -Bu fit14.py 0` 和 `$P -Bu fit14.py 1` 启动两条队列，日志在 cache/train0.log、cache/train1.log。同时用 `$P -Bu replay14.py development`、`$P -Bu effects14.py partial`、`$P -Bu verify14.py development partial` 重放并先行验证开发集 E19、E21。历史入口只在选模冻结后运行。先行统计仅含 E19、E21 主族，最终统计重建全部四族。图表由 `sources14.py` 导出 CSV，`paper/plot.py` 可脱离数据和模型从三个 CSV 重绘。

训练中断后使用 `$P -Bu run.py resume`。先确认原队列已退出，勿并发重启同一成员。完成标记使完整成员跳过。每轮原子写入模型、优化器、独立 GPU 批序生成器、最佳损失和曲线，恢复到最后一个完整轮次。每个成员在第 1 轮结束执行实际读回，核对参数哈希、曲线和最佳值，并逐轮比对下一批次序。重放按成员缓存，完成的 parquet 跳过，缺失的节点轨迹按冻结权重重建。缓存与本次代码、权重和样本绑定。跨版本重现应使用独立工作树和空缓存。

## 输入与访问范围

- [data.json](results/data.json) 和两群 sources.json 记录注册表、清单、时间、航段和逐日志传动比约定。训练与验证使用 V2 历史缓存和 V3 原生监督，积分端点回到每段 trace。训练的 d1263c4d…:1 在 V2 coverage_train.csv 中 cache_windows、candidates、admitted 均为 0。验证 27 航次均有窗。
- [members.csv](results/members.csv) 含 135 个成员的实际路径、来源、种子、轮次、参数、归一化、权重摘要。优先 V8 路径索引和 V9 的 50 步成员，补以 V10 的 27 个 50 步成员。V7 原始和补充轨迹已有自主原生长表。V8、V9 的 native 仅复用累计端点，diagnostics 仅做节点核对。缺少的区间、段内支持和重置模式由冻结重放补足。
- V6 历史受限投影只含名册的 28 航次。开发重放在 cache/frozen 下冻结 96 份纯模型文件，每次加载前比对 V10-lite 权重摘要。V14 的文件本身在原白名单范围内。历史入口 scoped14.py 在 exec 前原样调用 V11 Landlock，负对照为读取根 AGENTS.md 被拒，再用 V12 checked 核对 V11 的九项投影、航次和文件身份。不扩展白名单，不打开完整 test 容器。只读归档统计与读取受限投影分开。不要直接调用任何带历史参数的推理脚本。
- 每群 V14 重放 18 × 11 + 78 = 276 组，涵盖 96 个不同冻结成员。E19 的 12 个 C2/C3 成员与 E21 重叠，K=100 两模式共用。E21 的 90 个 K=1 中有 72 个已有累计诊断，需重新得到互斥区间，另 18 个为 V10 三网的 1 s 训练模型。V8/V9 端点在容差核对后直接沿用。原始节点预测、积分矩阵和权重均留在 cache，不入库。
- [selection.csv](results/selection.csv) 的 raw、joint、last、original_last 分别指新模型 RAW 最优、联合最优、末轮和旧 C1 同轮。相同模型同轮推理去重。各群 new_predictions.csv 关联预测与权重。训练时只改变损失，单一前向同时回传两项。V3 同一批索引顺序含末尾补齐 113 项，V12 已有批序摘要用作独立对照。每个 config 的 grad_raw_avg_graph_error 依次是两个批的 RAW 梯度范数、AVG 梯度范数及联合 CUDA graph 对动态图最大梯度差。

## 结果和估计量

两群文件均在 results/development 和 results/historical_holdout 下。auto、reset、new、harmonics 四个 parquet 为逐航次逐种子数据，前两者的 steps、start、end、k 单位为 20 ms 步。full 为累计，interval 为互斥，inside 为完整拍落入同一段且下界插值支点也在段内。history 模式表示重新编码。原生样点按各自时钟插值，前段到达预测归前段，后段起点使用替换值。控制取原日志，未来实测运动仅在离线干预中使用。harmonics 的 total、slow、fixed 分别是完整拍支持上的 RAW、因果拍均和固定一至三阶谐波 MSE，amp1–3 是逐拍振幅绝对误差的窗口均值再按航次平均。

effects.parquet 的 value、lo、hi、seed17/29/43 给出点估计、逐项区间和种子。E18 的 RMSE 与 E21 的 performance 中六轴和三维为 RMSE。G、B、D、U、R 及相应差量均为 MSE，velocity、rate 为三轴和。H 和相关时段对比中六轴为 MSE 差，三维为 RMSE 差，score 为逐种子六轴相对保持初值 RMSE 的均值之差。H_change 是后训练时域减前，abs_reduction 是前者绝对差减后者，每次抽样先按固定种子汇总再取绝对值。start=end=−1 指末段减前段。D_without 为移除指定种子后的两种子均值，单种子栏留空。贡献比例按均值之比逐次重算，分母区间跨零时不输出比例。成本 cost 为新减旧，收益 U 为旧减新。

[主判据](results/hypotheses.csv) 保留四族共 26 项 × 两群。每群按航次 ID 排序，用 V10 的随机种子 17 和 multinomial 生成 2,000 组共享计数。V12 同步区间采用样本标准差和各次重抽相对点估计的最大绝对标准化偏差的 95% 分位数。stable 还要求三种子同向。独立核验使用重复航次索引直接抽取逐航次数据，重建点估计、逐种子值、逐项和同步区间。原生核验用 V8 逐窗插值和 V2 原读出，对一个完整航次复算，并从其余航次抽窗。浮点比较按 atol 再 rtol，forecast 为 2e−4、1e−4，native 为 2e−5、5e−4，双精度恒等式及独立统计绝对误差不超过 1e−10。

## 执行记录

六次正式训练均未中断。首轮读回后按原批序继续，没有额外训练成员。选模和新旧权重复算使用 `run.py selection`，随后并行执行 `run.py e20` 与 `run.py history`。验证采用两套固定口径，开发集先行检查后，两群共同执行 statistics、verify、paper、release。初次 E20 统计中 pandas 的嵌套查询未解析外层模型变量，改为显式传参和布尔索引后从已有逐航次数据重算。未修改训练、权重或统计定义。初次单独试运行 V11 的 --check 时，工作目录导致其子进程找不到 inputs，正式入口使用绝对脚本路径，保留原 Landlock 限制，负对照和 V12 身份核对均通过。重放合并表时 pandas 对部分没有旧对照的误差列给出未来类型推断提醒。这些空格只表示没有原节点或原生对照，逐航次 MSE 不缺失。

段内支持按通道计数。开发集 K=25、50、100 均有 2,851 窗。历史 K=25 的速度和角速度分别有 3,376 和 3,375 窗，K=50、100 均有 3,382 窗。此前预计 K=25 也覆盖全部窗口，核对实际支持后按真实有效窗报告，两个通道均覆盖 28 航次，所有模型和模式共用同一时钟掩码。主分析仍保留全部窗口。
