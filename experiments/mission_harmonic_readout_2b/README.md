# Mission 2B

[中文报告](report_zh.md) · [预注册](program.md) · [分区图](comparison.png)

只读任务 30fd0238084f4baa8cf5bc0bd05c385b206aa9b3 本目录 PROMPT.md。父版本 03d07ab24ec982295a43a9c4676ede5f0fe97253，预注册 7c07c507。依赖同服务器的 2A 结果工作树 local/{locked.npz,history.csv,clocks.json}、本树 mission_output/archive 中 train 名单和 y/head/u/phase、V25 sources.csv 指向的三份 B1 折参数和 V21 两组各九个折成员的权重与输出。只按原路径读，不写旧目录。

在本目录使用 Linux fork 环境，保持断言开启。冻结核验并行 9 个成员任务，投影与删日并行上限 22。旧模块存在导入时执行和默认数据加载，frozen.py 仅提取父版本 CausalBlock、Deploy、Predictor、Forecast 类定义，按 V20 wide 建立同形模块并严格加载参数，用本折 D2/P2 替代默认初始化。采用 CPU inference_mode，WD 记录 cell 的输入，F 仅按日期抽样核验。没有优化器或训练步骤。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
py=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
"$py" prepare.py
"$py" forecasts.py
"$py" bounds.py
"$py" verify.py > verification.txt
"$py" figure.py
```

- inputs.py 与 frozen.py 负责身份、历史特征及冻结核验。support.csv 为 TS 顺序键哈希、核检验，replay.csv 为成员对账。prepare.py 仅在忽略目录 local/ 保存中间数组。
- forecasts.csv 与 forecast_*.csv 仅为真实预测。days、folds、seeds 含各组 MSE 和配对差，确定性组只算一次。contrasts 为日簇区间。
- oracle*.csv 全部使用评分标签，仅记录投影能量及汇总。members 为折×种子，folds、seeds 为单维汇总，alignment 为同列数差，delete 为删日后全局重算，numerics.csv 为数值残差上限。没有输出投影系数。verification.txt 包含四项乘积、参考后缀及删日对账。
