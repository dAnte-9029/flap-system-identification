# P1 S02 T01 · Mission train 接口

[中文结论](report_zh.md) · [候选适配矩阵](adaptation.md) · [比较配置](config.json)

交付唯一父版 `5e51091480a365d0ed4a517d27b258d55a906a5e`。科研读本 `e143e8baaee98d52b9a623e4416b35f551479c4c`。两者独立。项目根目录作 cwd，`interface.table` 通过 git show SHA:experiments/... 取表，不导入旧程序。若缺对象，仅定向获取并用 ls-remote 核对该分支仍指向固定 SHA，勿改成本地工作版。

```bash
git fetch --no-write-fetch-head --no-tags --refmap= origin refs/heads/research/p1-stage1-review-20261224
git ls-remote origin refs/heads/research/p1-stage1-review-20261224
```

须在原服务器保有固定版 mission_propagation_cross_date_v25/sources.csv 指向的 train.csv.gz 和 train_y.npy，1A 已验 verified.npz、inputs.npz、clock.json，1B/C selected.csv。检查另需 1B history.npz、1C fits/theta.npy。重评分还需 1B locked.npz、1C fits/normal.npz 及 mission_harmonic_history_v21/sha256.csv 所列 27 个 train 折文件。1A–C 均在 outputs/mission-p1-horizon-1{a,b,c}/local。缺件应恢复原件，不启动旧任务。只读 train，保留 Python 断言。此处 Mission 以既有专用清单及缓存为准。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
D=experiments/mission_p1_s02_t01
export PYTHONPATH="$D"
"$PY" "$D/check.py"
# 如需从原件复算，使用一个不存在的输出子目录
root=$(mktemp -d)
"$PY" "$D/compare.py" "$root/tables" &&
MPLCONFIGDIR="$root/mpl" "$PY" "$D/publish.py" "$root/tables"
```

只读已交付表时直接 pandas.read_csv 即可。图和 averaging.csv 可由三张压缩表在新目录用 publish.py 生成。后者基于留十位有效数字的逐日收益，写表后一致性允许约 10⁻⁹ 绝对舍入误差。

## 按折和键调用

```python
from interface import Mission, direct_tokens
from score import score, periods, cols
m = Mission()
f = 0
train = m.keys(f,"train")                     # 其余八日 dense
test = m.keys(f)                              # 默认 TS
batch = test[:32]                             # (key, idx) 有序 MultiIndex
tokens = direct_tokens(m.inputs(f,"eval",batch))
for k,x in enumerate(m.inputs(f,"eval",batch,held=True)):
    command = x["ref"][:,-1]                  # 本步参考
    # 递推只传自己的状态，初值取本窗历史和起报
# 训练侧单独调用 m.labels(train[:32])。模型只接收输入字典。
# 外部产生按 test 排列的物理量 pred 后
# daily = score(m,f,test,pred)               # 4 日 × 57 时段 × 9 指标
# dense 需 test=m.keys(f,"eval","dense")，并传 support="dense"
```

接口拒绝越折、重复或空键。评分须整折齐全，允许与预测同步重排。标签和预测均 N×50×6，顺序 vx、vy、vD、p、q、r。m.rows 可查日期、架次、段、时刻，m.positions(f,side,keys) 给出行号。训练标准化、参数与内部选择只准用对应 train；同折两侧都用 f 的时钟。periods/cols 给出评分维，合并三折共 12 日，再平均种子 MSE，最后开根。

每步字典的 R 为 N×25×8，origin 为 N×8，通道从 roll、pitch 到六主轴。past/start 为历史及起报机械角、Hz。ref 是 N×(27+k)×3 的滚转、俯仰、推力参考，保持归档刻度。theta 为未折回预计角，delta 相对起报，cs 依次 cos、sin、cos2、sin2，hz 为预计频率，lead 单位秒。可选 L 两行是中点截距和归一时间斜率，raw 四行为两阶余弦正弦系数，H 为目标旋转后相同布局。均为每行八通道。小批调用，按需选字段。

direct_tokens 将静态项和 past_ref 前 26 点单列，command 和预计量、H 的第二维是 50 个目标步。**这是一整段令牌，时间维混合必须下三角**。任意全连接跨步、双向卷积、整段归一化都须检查。无此保证时逐 k 调用 m.inputs，只给当前前缀。held=True 在两条路径同时延拓 u[26]。切换条件时重新生成输入。

新适配器使用 check.suffix(adapter,y,u,ph,clock)。取 N×76×8、N×76×3、N×76×2 测试缓冲，未来运动与时钟可直接填哨兵，见 check.py。adapter(y,u,ph,clock,k,held) 每次从头重建，返回第 k 步所有可见量的数值数组字典；整段实现应先全量计算再截取被测输出，递推实现从头推进到 k。固定随机性，严禁复用未扰动缓存。现有检查只覆盖新接口。模型实现后仍须将真实读出接入此测试。
