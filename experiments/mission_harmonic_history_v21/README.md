# Mission V21 复现说明

从仓库根目录进入 `experiments/mission_harmonic_history_v21`。使用项目 Python 3.11、PyTorch 2.7.0+cu128 与两张 4090。训练由两个单卡进程处理，物理设备 0/1 各自映射为逻辑 0，导入旧代码后恢复环境并核对 UUID。队列按种子和模型交错分配。训练脚本检查当前卡的计算进程，遇到其他任务会在检查点退回等待。请在同一目录只运行一个队列。

```bash
bash reproduce.sh
```

从头重建已锁定的研究路径。需要相邻的原 V20 工作树 `../../../mission-model-finalization-v20`（5678d1f），本工作树继承的 Mission 归档，以及 V9 Mission 网格缓存（可用 MISSION_V9_CACHE 指向相同内容）。所用文件绝对路径及 SHA-256 见 sha256.csv。所有新权重、岭系数、优化器临时状态、逐窗预测与中间文件均在本目录的 local/，不提交。复制到新机器时须重训或恢复对应本地文件。运行中断后重跑同一命令，从最近 1600 步边界恢复模型、Adam、进度曲线，按固定种子重建采样索引并校验与 Wide 一致。已具备最终权重和预测的成员跳过。已完成训练且保留 E0、E1 文件时，可运行 `bash reproduce.sh evaluate`。如改变设计，使用新目录，以免复用已有缓存。

|文件|内容|
|---|---|
|program.md、research.yaml|设计、固定协议和各阶段决策|
|mission21.py、ridge.py|E0 原始预测融合，E1 交叉拟合残差及迁移|
|network.py、fit21.py、dual.sh、idle.py|结构、分阶段优化、调度与恢复|
|scores.py、strata.py、application.py|配对物理指标、分层与应用诊断|
|check_contract.py、verify.py、replay_final.py、independent.py|重算训练统计和时钟、逐步前缀与权重复放、独立解码器、独立轴与向量 RMSE|
|frozen_cost.py、tables.py、paper.py、inventory.py|成本、结构、图表、哈希|
|members.csv、folds.csv、contract.csv|成员、样本序列指纹、留日分配、统计重算误差|
|summary.csv、seeds.csv、dates.csv.gz、flights.csv.gz|分层评分，train 表示整日外折。near 为 20–200 ms，all 为 20–1000 ms，数字为单一提前量 ms|
|paired.csv.gz、transition.csv、complement.csv|绝对和百分比改善、嵌套区间、过渡指标、互补项。dates/flights/seeds 是严格胜出数，数值等价的尾段不据此作判断|
|ridge_*、conditions.csv.gz、limits.csv|残差分解与评分、分层结果与训练阈值|
|learning.csv、corrections.csv|固定预览曲线及梯度，门前和门后逐轴 RMS|
|app*.csv*、resp*.csv*、examples.csv|应用诊断、扰动响应、代表起报。control 为原参考数组 0、1、2 列|
|architecture.csv、verification_cost.csv、frozen_cost.csv|模型表、单成员训练与推理、组合及外折岭回归成本|
|independent_max.csv、decoder_check.csv|独立数值复核|

## 推理

在本目录用项目 Python。下例仅从开发集取一个起报。部署需原始历史运动、相对航向、已知三路参考和起报相位/扑频。参考缺失情形须显式构造计划。未设置未来实测输入入口。

```python
import torch
from network import MissionPredictor, Data, raw
model = MissionPredictor(seed=17)
with torch.inference_mode():
    y = model(*raw(Data("dev"), slice(1), "cpu"))
assert y.shape == (1, 50, 8)
```

图文件均有同名 PDF 和 PNG。leads 为主曲线，transition 为过渡，ablation 为种子与均值，propagation 为同门机制区间，mechanism 为门前后幅值，training 为预览与梯度，flight 为真实波形，restart 和 sensitivity 为应用诊断。代表起报按开发历史机动度中位数及周期投影第 90 分位选取，种子 17，未按模型胜负选窗。
