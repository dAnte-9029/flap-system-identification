# Phase X · 中间训练时域

同一批航次、窗口、归一化和评价时刻下，用新增 27 个成员与冻结 108 个成员配对。固定 2 s 预测窗口比较相邻训练时域的收益，并估计前段收益减后段收益，以区分早期收益集中、后段占优及反转。另列各自监督窗口结果。逐时域比较架构和共同 AVG 目标的配置差异。保留全部点估计和逐项区间，不用排名推定显著性。沿用 Phase VII 训练预算与收敛规则，主比较只载入 best_through_144.pt。开发集为主分析，补充队列仅在冻结后评分。

## 复算入口

从本目录运行，Python 使用 /home/zn/anaconda3/envs/flap-train-gpu/bin/python。先运行 audit.py data 核对训练输入，再运行 train_middle.py。训练完成后用 bash run_evaluation.sh 计算两队列结果。训练依赖原 Phase II、III 原生缓存，冻结评价使用 Phase VI 既有两队列的投影与拍周期档案。原 108 成员的评分取自 Phase VII 两份 flight_mse.parquet。首次运行启动矩阵时使用相同 Phase VII 双卡调度，唯一的训练参数变更为 50 步，随后将调度器的输出目录和步数改为可显式传参。原 Phase III 训练和模型实现贯穿运行。
