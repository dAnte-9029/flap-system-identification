# Mission 2A

[中文报告](report_zh.md) · [预注册](program.md) · [逐日图](first.png)

任务书为 handoff/mission-2a 的 d9229e55b0ad6e8dfac24ee4132746450609420e 下本目录 PROMPT.md。结果从父提交 3c95341c6e744a16765bcb959915577478e54489 独立分出。预注册提交 23e3e617。仅使用 V25 的 train，旧模块有顶层执行、导入路径和环境修改，故只读文件，不导入旧评分或训练模块。需要原服务器 V25 sources.csv 指向的 V9 缓存、V20 wide_17_fold{0,1,2}.pt（仅取 clock）及 /home/zn/QgcLogs 下对应的 73 个原始文件。无模型前向或训练。

在本目录按顺序运行，保留断言，Linux fork，24 个进程用于日志和积分，距离计算按三折并行。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
"$py" audit.py
"$py" match.py
"$py" verify.py > checks.txt
"$py" score.py
"$py" independent.py >> checks.txt
"$py" figure.py
```

- timing.csv 逐架时钟与配置。folds、dates、coverage 分别给折、日、架次的累计通过数。Lcandidate 和 Lpass 从 selected 独立筛出，TSXL 再取与 TSX 的交集。first、second、fixed 为评分可用数。
- limits.csv 为参考库阈值与标准差。balance.csv 按折列全对 pool、最近 nearest、阈内 pass 和模板 12 邻居绝对差分布。reuse.csv 为共同支持上的供体使用与一致率。quality.csv 为两拍积分、条件数和闭合统计。checks.txt 为独立检查。
- summary.csv 与 daily.csv 为汇总和逐日值。TS、TSX、TSXL 为不同支持。tightX、tightXL 为匹配更近的一半。gapX、gapXL 中 total/sync 对照 old/oldsync，分别表示原历史与提前 60 ms 的历史。trend、rest 为首拍趋势和余项，second 为第二拍，fixed 为五点。T/S/X/L 为各组 MSE 或分量能量，G/M/R 分别为 T/X/L 减 S，ev、ew、vv、ww、align 对应报告内积和内积差。rmse 只给未经分解的原量。所有逐窗中间量仅在 local/。

报告中的固件一致性可在原服务器从同一批日志版本核对。

```bash
tail -n +2 timing.csv | cut -d, -f2 | sort -u | while read -r version; do
  git -C /home/zn/PX4-Autopilot ls-tree "$version" src/modules/wing_phase \
    src/drivers/encoder/as5600/AS5600.cpp \
    src/modules/sensors/vehicle_angular_velocity/VehicleAngularVelocity.cpp
done | sort | uniq -c
```
