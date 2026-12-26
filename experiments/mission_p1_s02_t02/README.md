# 论文 1 第二阶段 T02

[中文报告和候选清单](report_zh.md) · [成本](cost.csv) · [合成参数](synthetic.json)

固定父版 38a563ae57704fde8c16581ed7ededcb7ffabebe。仅验证随机初始化接口，无数据分区、训练或优化器。模型只依赖 NumPy、PyTorch、同目录合成配置。核对脚本另需 git 中的父对象与 ~/reproduction/deepSI 中的固定 BSD 对象，按名称提取纯函数和模型核心，不加载整个项目。无需安装 deepSI。不要使用 -O。

在项目根执行，使用新建的空输出目录。保留四次检查顺序，CT 读取同目录离散通过标记。文件用独占创建，已交付结果无需重跑。

```bash
set -e
PY=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
D=$PWD/experiments/mission_p1_s02_t02
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_CACHE_DISABLE=1 CUDA_VISIBLE_DEVICES=1
export PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d "$D/verification.XXXXXXXX")
cd "$out"
"$PY" -B "$D/checks.py" TCN cpu
"$PY" -B "$D/checks.py" SUBNET cpu
"$PY" -B "$D/checks.py" POEM cuda
"$PY" -B "$D/checks.py" CT cpu
"$PY" -B "$D/bench.py"
```

接口示例，模块路径加本目录。用模型构造参数 cfg 传入对应折的常量，记录配置与模型一同保存。此处默认参数只供合成自检。

```python
from models import Predictor, Subnet, TCN
from poem import Poem

net = Predictor(Subnet())  # TCN(), Poem(), Subnet(continuous=True)
out = net(y, u, phase, held=False)
```

y、u、phase 为 CPU NumPy 批，详见报告。features 负责生成两项张量，predict 从这两项张量输出可微的原量纲预测。原始输入预处理不在计算图内。每个 JSON 的 B1/B8 行是各类污染的最大绝对差，peer 在单样本时为空。response 是相对未扰动预测的绝对差，at_k10 为脉冲当步，axis_max 为全窗逐轴最大，edge 为另加首末格脉冲的当步。passed 只代表断言通过。cost 的 serial_transition_or_field 只计隐状态转移或向量场调用。
