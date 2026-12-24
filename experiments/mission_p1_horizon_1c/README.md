# Mission P1 · 1C

[中文报告](report_zh.md) · [预定方案](program.md) · [主比较](primary.csv) · [数值核验](checks.csv)

## 复现

仅在另有计算授权、输出目录全新时运行。使用原服务器普通主仓库根目录作 cwd，代码目录可独立导出，但 1B、1C 必须相邻。父版 5c02071ae633db20561728f87ea27b2c1b3fa11c 及其 1A 父对象、本项目原环境和 1B README 所列 train 来源须在位。使用 1B config 的版本、时钟、折及算法。common.py 校验 1B 源码、配置及表与指定提交一致。保留断言，不安装依赖。

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
PY=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
S=experiments/mission_p1_horizon_1c
"$PY" "$S/verify.py" &&
"$PY" "$S/test_inputs.py" &&
nice -n 8 "$PY" "$S/fit.py" &&
nice -n 8 "$PY" "$S/analyze.py" &&
"$PY" "$S/test_tables.py" &&
"$PY" "$S/plot.py"
```

仅复读轻量表可单跑 test_tables.py。服务器私有目录为 outputs/mission-p1-horizon-1c/local，verify.py 和 fit.py 各要求专属目标不存在。1B assets.audit 的 selected 输出已重定向，原文件只读。1B local/selected.csv、history.npz、locked.npz 分别提供顺序、系数与预测。只将预测所需历史时钟、计分及离线诊断所需角度从核验时钟拆出。fits/normal.npz、oracle.npz 分存正常与实测替换结果，theta.npy 存预计相位。两次检查之间不替换本地资产。

## 表格索引

A、B、C 各有 bands 与 steps 两张 gzip CSV，可直接用 pandas.read_csv 读。method 在 A 为 ridge/rbf，B 为 fixed 冻结、refit 重拟、ref 参考，C 为 ridge。axis 的 xy 为 vx、vy 平方误差相加。period 数字为毫秒，all 全域，near/mid/far 为 10/15/25 步，end 端点，first/second 两拍，bias/centered 远段均值平方与去均值均方。带减号的 period 为同一对比的配对时段差。

- A 的臂名给 MSE，GH、GL、H、L、joint、I、VH、VL 及带减号项见方案。B 的 BL、BLH、VH 后接格名或格差，I 为交互，held 为 1B 重复列。C 的 empty、own、other、full 依次为不加、本组、其余、全加，joint 为 empty−full。
- mean 为等日均值，pct 为单一删减臂可定义时的相对百分数，lo/hi 为 95% 描述区间。f0–f2 为折均值，pos12、pos73 为严格正日、架数，min11/max11 为删一评价日范围。末 12 列给逐日原量，任一删日值为 (12×mean−该日值)/11。primary 另列 98.33% 区间与跨方法判定。方向与区间用未舍入值，表留 10 位有效数字，主表 12 位。
- phase.csv 按一二阶列出折回主值的平均绝对角、圆均角（rad）与平均向量长度。图由逐步均值直接绘制，无平滑。
