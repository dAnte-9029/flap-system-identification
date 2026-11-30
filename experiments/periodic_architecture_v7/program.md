# Phase VII · 五架构补充实验
以 Phase VI 的 556be5a 为基础，冻结新增 MLP、LSTM、Transformer × C1/C2/C3 × 17/29/43 的 2 s 监督模型。使用 Phase III 数据与训练程序，各成员 144 epoch、5,904 次更新，按本时域验证损失选择最佳权重，记录共同预算结果。若有成员未达到原平台判据，则同一批新增成员每次延长 16 轮至全体通过，同时保留第 144 轮共同预算与原模型比较。短监督与长监督均保留 0.2、0.5、1、2 s 全窗、端点及互斥区间。比较 0.5→0.5、0.5→2、2→2，主看训练域外退化能否随训练覆盖消减，以及在六轴上的依赖性。分析以航次等权、三种子、2,000 次航次配对重抽样为准。新增成员的九月留出属于见过原确认性结果后的补充实验。完整矩阵只在开发及补充评价中解释。实验 III 复用冻结 D/E 结果。

运行顺序为 train_matrix.py、frozen_scores.py、interactions.py、paper_results.py。原有模型的额外时间曲线分别用 frozen_scores.py 的 original 和 original_residual 分支在 development、historical_holdout 上打分，并以 residual_growth.py 绘制残余图。新增模型全部完成后，finish.py 冻结清单、产生两个队列的补充预测、计算完整统计并编译汇总 PDF。统计脚本以 OPENBLAS_NUM_THREADS=1 运行。固定 144 轮共同预算供论文配对；若追加平台训练，应同时列出平台诊断。所有比较均在同一队列配对，不跨开发与留出配对。实际预测轨迹条件于已记录的控制序列。
