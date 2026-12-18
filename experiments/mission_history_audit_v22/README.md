# Mission V22 复现

从 1bec68639e0b52433b76dbd8aa1fd88ce7f26950 派生，分支 research/mission-history-audit-v22。进入本目录执行。需要与本工作树同级的只读源。

- mission-harmonic-history-v21/experiments/mission_harmonic_history_v21/local 提供四组 T3 的权重与物理预测。代码、CSV、mission_output/archive 取自固定提交的新检出副本。旧代码导入时会在新检出的 V21 下创建空 local 目录，实际读路径由 audit22.py 明确指定，训练输出由 train22.py 单独绑定。
- mission-model-finalization-v20/experiments/mission_final_v20 的 weights、predictions 提供 Wide。mission-cross-date-v9/experiments/mission_cross_date/.cache 提供已入选架次的 20 ms 网格。
- 本机 Python 3.11.14、torch 2.7.0+cu128、NumPy 1.26.0、pandas 2.3.3、matplotlib 3.10.3，RTX 4090 ×2，驱动 580.173.02，i9-14900K。训练使用 V21 的 GPU UUID 核对及禁 TF32 配置，每个进程只见一张卡，GPU 0 跑 17、42，GPU 1 跑 23。出现其他计算进程时按原检查点退出等待。避免并发启动多个队列。
- 用干净工作树完整复现。已有本轮权重和逐窗预测时可跳过 debug 和 launch 两行。local 下保留 WH_种子.pt、同名 npy 和日志，不入库。运行分析会刷新本目录对应汇总。

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
"$py" preflight.py
CUDA_VISIBLE_DEVICES=0 "$py" train22.py debug
bash launch.sh
"$py" factorial.py
"$py" beats.py
"$py" frozen.py
"$py" frequency22.py
"$py" independent22.py
"$py" figures.py
```

读表先看 [报告](report_zh.md)。sources 记录输入 SHA256 和有序窗键，initial 为保留张量及采样序列指纹，alignment 为原表对账，cost 包含本地新档指纹。means 和 seeds 为物理误差，effects 为四格差及点态区间，energy 与 beats 为分拍能量及差。effects、beats 的 flight/date/seed 文件给出相应层级有符号数值，主表 flights/dates/seeds 为严格正值计数。curves、peaks 为静态减正向，terms 为门前拆项，clock 为冻结替换，coverage、base、replay、independent 为数值检查。表内 p2、q2 指分量 MSE，时钟写作 P2。
