# MISSION-YJ1.1-FAR-003

固定基线为 21c2578d80a5317fcb515240b30f89f530e07f3e。此次双卡预检阻塞，详见 report_zh.md。计算额度已用尽，禁止重发。

在副本根目录用项目解释器和 -B 运行本目录 checks.py 可复核合成损失、参数量与因果前缀。setup_far.py 将导入限定到副本并设置线程数。checks.py 定义 train 清单、折、种子、读入及校验。run_pair.py 为调度计算入口，local/ 独占创建，包含本地中间表和监测，不提交。science.py 逐架次归约。summarize.py 从本地归约表生成汇总，本次仅执行冻结 W 分支。

预定配置复用 V20 wide A+C 53 通道、61171 参数、D2 折内统计与时钟。26 点历史，20 ms 间隔，50 步直接输出，仅第 26–50 步计八轴加权平方损失。V19 fused Adam、梯度范数裁剪 1、前 3200 步批量 32 后 4800 步批量 128，学习率沿用 V11 fit.schedule，禁用 TF32。每卡一进程，末步固定。整日配对重采样预设 4000 次，随机种子 170042，未执行。

coverage 为日期覆盖，daily 为逐日逐种子，scores、seeds、fold_scores 为各层 RMSE。near 表示 20–200 ms，数字为单点毫秒。integral 为从起报累积的速度误差，net_after500 从 520 ms 开始累积。replay_scores 为归档预测重评分减 V20 表。energy_days 和 energy 为逐日及总体能量，projection 为真实水平方向评分。performance 仅记录预检瞬时值，时间单位秒，CPU 和利用率为百分比。
