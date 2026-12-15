# V20 复现

在此目录使用项目环境。保留分支内 V2–V19 的代码和小型结果，完整训练及回放另依赖同级 periodic-dynamics-architecture-comparison-v2、v3、v6、v13 与 periodic-v19 的本机缓存和归档权重，以及 members.csv 中的原模型相对路径。双卡按可见设备 0、1 调度。

```bash
export PATH=/home/zn/anaconda3/envs/flap-train-gpu/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python stats.py fixed
python stats.py confirm
python stats.py historical_holdout
python verify.py
python paper.py
```

以上从航次 MSE 复算，fixed 会暂写仅固定对照的开发表，confirm 恢复完整表。历史留出只在已锁定的 V12 范围使用。开发与历史的 metrics 表按 network、variant、seed、reference 查行，avg 为三种子；相对配对项只有同种子覆盖才列出。full、slow、fixed 分别是全窗 RAW、完整翼拍拍均、固定谐波的航次 MSE。各训练组同名 CSV 是成员记录，parquet 是航次数据。分组、实际逐层访问和参照见 configs.csv、round*.json，轮内编号跨轮连续。selection.csv 中 matched+matched 表示互相指定的同一组配对，只占一个名额。

从空的 local/ 重放既定研究时，依次执行下列命令。当前分支已有提交锁定的 selection.csv，勿再生成或改选。原始执行在每轮前才创建相应 JSON，依次见搜索日志和 Git 历史。初次锁定使用 python stats.py lock。阶段脚本按成员完成记录和批次缓存恢复，失败后以相同组名重跑。不要混用其他配置的 local/。权重与训练日志保留在本机 local/，回放中间逐窗数组按批释放。

```bash
python run.py check fixed
python replay.py reuse
bash stage.sh fixed
for i in 1 2 3 4; do bash stage.sh round$i || exit 1; done
bash stage.sh confirm
bash stage.sh historical_holdout
python verify.py
python paper.py
```
