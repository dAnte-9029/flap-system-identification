# Phase XV 复现与审计

起点 `438bd405c839862bea5d2b7cd8b18fdfd708a74f`，父提交 `d2464239563475fa12e13e9ab9631747e278563a`。计划原文保留。[冻结设计](research.yaml)与[执行文件摘要](results/frozen.json)确定输入、条件和统计。结果提交用本目录的 `git log -1 -- .` 定位。零训练，不需要优化器或训练入口。

## 命令和恢复

从独立工作树根目录执行。使用项目 Python，版本和成员信息见 [preflight.json](results/preflight.json)。CPU float32 最高矩阵精度，每个种子一个工作线程，积分和统计使用 float64。不要启用 -O。

```bash
cd experiments/periodic_architecture_v15
P=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
$P -Bu run.py preflight
$P -Bu run.py test
$P -Bu run.py development
$P -Bu run.py history
$P -Bu run.py statistics
$P -Bu run.py verify
$P -Bu run.py paper
$P -Bu run.py release
```

实际开发执行按以上入口的子命令完成，依次为 common15.py、replay.py development test、replay.py development、measure.py development、paired15.py development、audit_stats.py development、independent.py development。历史补充前冻结源码和判据，使用 run.py history、statistics、verify 及 paper、release。verify 覆盖两群并复算全部四族。单独重绘可用 `$P -B paper/plot.py --csv`。一键顺序运行用 `run.py all`，中断后在原进程退出后用 `run.py resume`。两者都先重验身份，随后只补失效或缺失的预测，重建派生统计。如需改变设计另用独立工作树，勿覆盖已冻结运行。

## 输入权限

1. [成员身份](results/preflight.json)来自 V14 成员表和同级 V14 cache/frozen，核对 V8 原始路径与摘要、V3 训练统计、选模轮次、每个载入张量和归一化向量。历史进程直接读取 V11 白名单内同摘要原始权重。V11 的公共身份核验会核查其原有 C1 索引，实际前向仅 TCN / Transformer × 17 / 29 / 43 的 C1。C2 只读 V14 统计。
2. 依据原生注册表解析 velocity_rate_multistep_v1。V12 checked 调用 V11 resolve，对照 V14 已核验的九项受限投影与 trace 身份，逐窗核对 flight、segment_id、window、decision_us 和源采样索引。两群 inputs.json 保存来源和每航次传动比。沿用原日志 FLAP_RATIO，编码器相对原点不跨日志对齐。V14 的规范数据元信息检查不引入 canonical 样点。
3. 历史新推理、评分和独立读取原生记录均由 scoped.py 调用 V11 Landlock 后 exec。根 AGENTS.md 的读取必须被拒，V12 再次检查隔离。白名单不扩展，历史仅 V6 两个获准日期，完整测试容器与封存、保留数据均未打开或散列。常规统计只读已生成的逐航次表。

## 时间与干预

每个群在 results 下独立存放。clock.npz 是逐窗时钟记录，window 与 cycles.parquet 顺序一致。stamps 的维序为窗口、节点 0–100、通道 v/w、五个以秒为单位的字段，依次为完整周期 T、节点减最近原生时刻、真值插值右支点相对决策时刻、编码器测量与可用时间相对决策时刻。初值取历史末个已发布点。对照 V1 的 good、时钟连续性、编码器可用时刻和周期；节点真值按 V8 双侧插值后取 float32。预决策误差为零。积分用区间交集上分段线性基函数积分，左端截断后仍除完整 T。coverage.csv 中 E22_prefix 是启动不足一拍部分，short_nodes 只计 1–99，points 为平均窗伸入决策前的原生点。

- E22 分别在各自历次未校正到达误差上计算 s 和 f。到达不回写，出发只影响下一段。A/B/C/D 的缓存包含 arr、dep、corr、inc。D 直接以对应实测状态重置，B、C 从归一化状态减去物理校正除尺度。网络记忆连续演化。
- E23 前缀等价重放到 50，逐批对照自主到达值。分支递归深拷贝全部张量和容器，验证底层存储地址不相交。缓存保存第 51–100 步 arr 和 inc，首次更新的 base、context 和物理 correction。后续不再替换。self_plus 和 other_plus 的 correction 为负，实际为输入加扰动，other_minus 对应减扰动。自身负号复用 input_C。两网各自接收同一种子、窗口下的两份六维扰动。
- 主评分追溯每一原生 AVG 行左界两侧及后续原生点到预测节点的非零权重。设 t* 为两通道真值所需最晚右支点，E24 再与相位所需编码器右支点取最大。左界、最早原生支点和最早非零节点时间都须严格晚于 t*，且节点至少为 51。精确节点归前一段，零权重不计。mask 按时钟生成，对自主 A、所有通路和两网共用。每窗首个有效读出、原生点数、最晚允许参考时间见 cycles.parquet。
- E24 在 (0,1] 原生点上运行 E7 beats，两个通道共同合格的最近两拍联合拟合固定前三阶。cycles 为拍号，v/w_n1、n2 为样点数，age 为末拍距干预秒数，cond、rank 为联合矩阵条件数和秩。相位仅用编码器相邻插值。h 的线性估计只在完整拍点上有权重。未满两拍退出 E24，H/N 只推理有效窗。A/C 在同一子集按新掩码重算。

## 缓存与结果

cache/群名 下每个成员条件一份 NPZ，先临时写入再原子替换，JSON 摘要最后原子替换。绑定实际推理源码及外部接口、配置、成员及实际参数、数据来源、掩码版本与内容、数值库版本。读取要求绑定、条件文件名和 SHA-256 均匹配。缓存索引见 cache.csv。原生核验与配对统计不依赖既有最终表的计算逻辑。

flight_seed.parquet 按 stage、condition、metric、flight、model、seed 唯一。J 为原生 AVG MSE；power 为分量平方；cross 为 2hn；reconstruction 为 f²−n²；reference 为原生误差同界积分；same_sign 为逐轴同号；acute_angle 为六维点积正值比例；normalized_norm 为按训练尺度归一化后的六维范数。delta_first、delta_first_sq、raw_shift_sq、avg_shift_sq 分别记录首步增量差、其平方、后续节点和有效平均读出的预测变化平方。R 为两份扰动和正负等权。六轴量存 vN 至 r，单值量存 norm。未使用的列留空。按点、窗、航次、固定种子分层等权。

effects.parquet 中 raw_metrics 指直接度量，RMS 在每次配对重抽后开方。G 为 Transformer 减 TCN，U 为 A 减对应条件，X 为 G_A 减 G_Z，L 为 X_C 减 X_B。abs_gap_reduction 先合并种子再计算绝对差的减少。使用 V14 航次排序与随机种子 17 的 multinomial 计数、2,000 次共享重抽。primary.csv 及合并的 hypotheses.csv 记录 10、8、2、8 项同步族。V12 中心化最大标准偏差按样本标准差计算，同步区间排零且三个种子同向才标正或负。

独立核验使用全体时钟的可用后缀阈值重建掩码哈希，对两网种子 17 的完整一个航次和全部通路用 V2 原生积分复算，另测精确节点、跨界、哨兵、晚到标签与已知谐波。用重复航次索引独立重建全部主效应、种子、逐项及同步区间。验证容差见配置，顺序为 atol、rtol。运行过程中没有删除异常轨迹，未更改设计或更换种子。

发布检查初次导入时命中了 V11 的同名 run 模块，随后还发现外部 PDF 检查缺少 subprocess 导入。已调整发布脚本的导入顺序和依赖，重新执行通过。两处均只涉及发布核验，冻结的干预、统计与数据不变。三份 PDF 的 pdfimages 检查均无位图。

发布时的逐节点交付表 node_clock.parquet 按 cycles.parquet 窗口顺序、节点 0–100、速度再角速度展开。period_s 保留双精度秒，另四列按原时间戳存整数微秒，核对转换误差小于 1e−10 秒。未压缩为列式记录前的 clock.npz 仅保存在本机 cache 并由工作目录的忽略链接引用，重新运行 development 和 history 会重建。缓存轨迹和原始权重均不进入提交。
