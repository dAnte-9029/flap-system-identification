# Mission P1 · 1A

[中文结果](report_zh.md) · [冻结方案](program.md) · [逐步曲线](curves.png)

科学父版 21c2578d80a5317fcb515240b30f89f530e07f3e。仅用该版 V25 sources 所列 train、对应 V9 网格和 seed 17 三折时钟，以及 2A 已审计缓存。需要原服务器已有只读挂载。原日志仅 stat。旧实现未导入，历史与投影公式据 2A match.py、score.py 独立落地。程序用 git show 读取固定版表。2B 的 M 是本研究 C。无神经网络执行。

## 复现

在获准的新运行目录下设置 P1_LOCAL 指向全新私有空目录，从本目录按序执行。使用项目规定的 flap-train-gpu Python 3.11.14，NumPy 1.26.0、SciPy 1.15.3、pandas 2.3.3、Matplotlib 3.10.3。单进程单计算线程，限制在 small 配额内。当前产物的逐窗中间量在项目相对位置 outputs/mission-p1-horizon-1a/local/，复现请勿覆盖。

```bash
set -e
: "${P1_LOCAL:?set a fresh private directory}"
export P1_LOCAL CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$P1_LOCAL/mpl"
ulimit -v 8388608
for stage in assets construct fit score summarize verify plot; do
    python "$stage.py"
done
```

## 表字段

- coverage 是按原清单首次出现顺序编号的架次，raw 为去重前窗数。libraries 的 target 为 outer 或内留日期，library 为库窗数，cap 为 X/L 上界，其后为距离尺度。TS、TSX、TSXL 列均为目标窗数。
- coef 和 fit_steps 的 main 用全部 TS，joint 用内层 TSXL。source 为本窗 self 或供体。rawD、rawU 为未裁剪比，E 数字为结点毫秒，rank、cond 对应能量加权设计，face_gap 为与枚举盒约束各面的最优目标差。逐步 ev、vv 为拟合日等权的未缩放分子和分母，D 用其跨步和之比，E 用 vv 加权插值设计，U_bound 为边界命中。joint 只有 E 参与预测，附列 D/U 仅为充分统计换算。
- daily 是各日架均后的 MSE 和分解，risk 是宏均及其平方根。此两表 ev、vv 采用**已乘该臂系数**的校正量 w，即 ⟨y−A,w⟩、⟨w,w⟩，A 减该臂为 2ev−vv。B 列给原始 v。两拍先插值再积分，分量先投影再求内积。arm 的 BX、BL、EX、EL 保持本窗 B 或 E 比例替换来源，Jself、JX、JL 是三方分别重拟合。
- period 数字为毫秒，all 全域，near/mid/far 为近中远，end 为 1 秒，first/second 为两拍，trend/sync/rest 为顺序投影。contrasts 的 diff 是左减右，axis 的 q-p 为轴差，raw 单位 (rad/s)²，scaled 逐轴除以同支持全域模板宏 MSE 后再作差。mean、lo、hi、pct 为均值及百分位区间与覆盖百分数。fold0–2、pos_days、pos_flights、flights、omit_min/max 分别为折均、严格正向数、架次总数及删日范围。stable 仅两项主差判定。paired 给分段、分量及变化的逐日值和删除该日后的均值。逐步配对可由 daily 同键直接相减。区间与删日均固定预测。
- checks 是两拍与旧表逐日和宏均复核的最大绝对差及投影、积分、收益恒等式误差。independent 是独立 24 窗积分预测、主差与区间、写表精度核对。脚本内其余门槛用断言，保持启用。所有 CSV 均为汇总，无逐窗数据。
