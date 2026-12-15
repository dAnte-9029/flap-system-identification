# Phase XIII 复现

计划提交 `bc76f816b34c172f4c7084bad32439348563ed40`，父基线 `11fdb5960ece4cc855409ec10ff8b24d50730e2c`。保持同级 V2、V3、V5、V6、V7 工作树和 CUDA 设备记录。Python 3.11.14，PyTorch 2.7.0+cu128，NumPy 1.26.0，pandas 2.3.3，双 RTX 4090。工作树根目录执行以下命令。下列命令为执行记录，已有交付仅用下文 review 复核。不要在已完成的工作树重跑预检、短训或拟合。

```bash
cd experiments/periodic_architecture_v13
P=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results cache logs paper
"$P" -Bu run.py preflight
"$P" -Bu run.py e15
"$P" -Bu run.py test >logs/tests.log 2>&1
"$P" -Bu run.py smoke >logs/smoke.log 2>&1
"$P" -Bu run.py audit 1 >logs/audit1.log 2>&1
# 下列命令记录调度调整后的入口。要复现当前结果，保留已完成的 18 个成员及其预检文件。
tmux new-session -d -s phase13_remaining16 "cd $PWD && $P -Bu run.py remaining16 >>logs/remaining16.log 2>&1"
tmux new-session -d -s phase13_post16 "cd $PWD && bash post16.sh >>logs/post16.log 2>&1"
"$P" -Bu run.py status
```

实际执行分四段。第一段在原配置下用 run.py queue 1 和 queue 0 分卡执行，GPU 1 完成 9 个 E16 和 9 个 E17，GPU 0 未启动训练。收到用户新指令后停止原等待进程，暂停 E17。保留首次冻结记录，frozen/ 保存调度调整前受影响的源文件。调整后用 run.py remaining16 只执行 matrix.csv 中原卡为 0 的 E16 行。第二段先在 GPU 1 完成 transformer_PoolH_17。baseline0.csv 的 source_gpu、source_uuid 记录原卡，gpu、uuid 为跨卡基线复算设备，paired0.json 记录本次代码及初值。当时 E17 不完整，未作比较。首次迁移入口导入到旧版同名 run 模块而中断，修正后再启动，没有发生重复更新。旧等待进程已退出。

第三段在暂停后从 19 个完整成员继续，依据 dynamic16.json 使用两张空闲卡。保留 10 个 E16 和 9 个 E17，只运行剩余 8 个 E16。每 3 秒查询占用，每卡串行，新增成员实际设备以 models.csv 的 gpu、uuid 为准。冻结前文件在 frozen/，第二段设备适配的版本在 frozen/migration/，当前版本允许同型号 GPU 间调度。无成员从训练中途恢复。post16.sh 只在全部 18 个 E16 结束后运行。当前版本的 remaining16 用于接续原卡 0 对应的 9 个任务。

第四段从阶段提交 `298893434db97dc58e32c6803feaca5c48af788e` 继续。收到完成 E17 的指令后，先核对工作树、设备、E16 已完成记录、固定配置及配对初值，沿用原训练实现 fit13.py。调度先跳过已完成的 27 个成员，仅对原卡 0 对应的 9 个 E17 进行训练。results/E17_dispatch.json 记录代码和输入摘要，results/jobs.csv 为实际状态。results/paused_members.csv 保存阶段交付时已完成的 9 个 E17 记录。第一段和第二段的代码及冻结签名可从阶段提交和 frozen/ 查回。

```bash
tmux new-session -d -s phase13_e17 "cd $PWD && $P -Bu run.py e17 >>logs/e17.log 2>&1"
tmux new-session -d -s phase13_post17 "cd $PWD && bash post17.sh >>logs/post17.log 2>&1"
"$P" -Bu run.py status
```

若在全新独立工作树复现全部实验，使用空的运行目录，保留原始 matrix.csv、freeze.json、dynamic16.json、训练输入和原模型。在原服务器同级目录、相同环境下按前述命令执行至 audit 1。在 GPU 1 空闲时，先用以下循环复现第一段，再顺序执行 E16 的两条 tmux 命令。待 post16 完成，执行 E17 的两条 tmux 命令。已完成的服务器副本不执行此循环。

```bash
for uid in $(awk -F, '$1!="E15" && $3==1 {print $2}' results/matrix.csv); do
  V13_DEVICE=1 "$P" -Bu run.py fit "$uid" || exit 1
done
```

本次预检分开执行了 `from base13 import *; native()`、`from audit13 import *; check_data(); inputs.tapes(DEV,False)` 和 `from audit13 import *; audit(1)`，均用上述解释器的 -u -c。E15 用 analysis13.e15()。测试直接用 -m pytest -q -p no:cacheprovider test_phase13.py，接续后追加 -m pytest -q -p no:cacheprovider test_e17.py，短跑用 -u smoke.py。迁移审计和训练按卡串行。E16 重启用 `"$P" -Bu run.py remaining16`，E17 重启用 `"$P" -Bu run.py resume`。先查 tmux 会话，避免重复。每轮原子保存 cache/成员/resume.pt，包含选中权重、当前参数、优化器、CPU/CUDA RNG、独立排列生成器、批次摘要和曲线。恢复只从最后完整轮继续，未保存的部分轮可能重做。保持硬件和解释器，恢复不保证逐位一致。

post16.sh 在 E16 完成后运行 score16、verify16、figures16。post17.sh 等到 E17 全部完成后依次执行下列前三项，无需重复。第四项用于最终打包。

```bash
"$P" -Bu run.py score
"$P" -Bu run.py verify
"$P" -Bu run.py figures
"$P" -Bu run.py release
```

只读复核和按图源重新出图分别用

```bash
"$P" -Bu run.py review
"$P" -Bu paper/plot.py --redraw
```

## 接口与证据

- base13.py 在导入历史实现前指定输出根。V11 的 resolve、tapes 和 V12 的 native_check 仅调用 development。训练只加载 V2 train/validation 和 V3 同分区扩展，签名逐项对照 V3，结果和 V12 data.json 全等。原生注册清单仅用于元数据及训练、验证身份，canonical 仅核对注册契约。旧脚本的双人群入口不调用。results/development 下保存来源、逐窗键、时钟和固定支持核验。结果中的 ../periodic_architecture_v13 路径相对 V13 目录也可解析。V11 inputs.json 内部相对路径按原 V11 目录解释。
- 预锁定 research.yaml、矩阵、训练代码与 E15 身份见 results/freeze.json，各卡在首个正式更新前分别锁定 paired0/1.json。原代码未留逐批索引，initial0/1.csv 的 epochs 为同环境按原代码重建的每轮 10,496 个 int64 索引 SHA256，order 为全程连续摘要。训练曲线逐轮保存实际摘要。initial 是参数摘要，shared 是原随机网络参数摘要，first 是首批零更新时初值加首步的 FP32 轨迹摘要。新支路只用隔离 CPU 流初始化，原参数逐张量核对。baseline0/1.csv 为原设备、SHA、入选轮和逐点重放差。
- 训练保持 V3 high、原生插值损失和 AdamW fused，严格小于才更新最佳轮。模型按 256 窗以 highest FP32 自主预测，控制为记录输入，未来相位只用于评分。cache/成员/{best.pt,last.pt,path.npy} 对应 results/models.csv 摘要，曲线在 results/成员.csv。临时短跑在 cache/smoke。旧轨迹依次按 native.json 的 members，partial 缓存按 matrix.csv 原卡 1 去掉 E15 排序，前 9 个为 E16、后 9 个为 E17。new 和 e17 缓存分别按原卡 0 的 9 个 E16、9 个 E17 排序。系数张量按真值在前、预测在后排列。projection17.json 记录 E17 成员顺序。新复现若没有历史 partial 缓存则用 prior17 单独投影原卡 1 的 E17。cache/development 下 old/new_scores 维度为窗口、六轴、成员、full 和 16 个合格拍指标，系数维度为拍、阶、余弦与正弦、真值及成员、时钟内三轴。
- 全窗在每个种子内求各轴 RMSE，整体为三轴平方和开根，归一化取相对 RAW 持续值的六轴 RMSE 比均值，再平均种子。合格拍按 E7 共同支持，五项 slow、fixed、between、higher、remainder 及十个双倍交叉项加回 total。signed.csv 是带符号差，full 减 total 还包含支持差异。复系数仅连接同窗相邻拍，零振幅也保留。read_steps 以每个入选权重在首批训练窗上比较同层相同输入的实际读出和原读出。filters 的梯度取同批原生损失。
- hypotheses.csv 中 F16I 为 Both−H−R+Full，其他项为 variant 减 reference，percent 和 F17P 是三种子平均 RMSE 的相对变化百分数。lo/hi 是逐项区间，sim_lo/hi 为同步区间。stable 为方向，0 表示未满足全部方向条件，seed_sensitive 单列。F17P 看 below5。独立程序另生成索引，显式抽取整航次复算全部主族，并从每航次首窗对原生误差直接梯形积分、最小二乘投影。图用逐项区间，判断只用预定同步区间和三个种子。


E17 直接比较按 Separate 减 Mean、Current、RU 的分量 MSE 定义。图中首三行以 RU 为分母，灰底两行分别以 Mean、Current 为分母。F17P 的 below0、below2、below5、below10 同时检查同步上限和三个种子，均为严格小于。recovery.csv 中 recovered 为 RU 减 Separate，remaining 为 Separate 减对应 Full。bidirectional.csv 将同一终点三项改善与两个骨干同时存在 PoolR 代价取交集。verification.json 保留 E16 已核验数值并追加 E17 复算，先前独立 E15 核验见 logs/independent15.log。训练和调度记录在 logs/e17.log、logs/成员.log，评分和复算见 logs/post17.log。
