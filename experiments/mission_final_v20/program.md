# 第二十轮实验合同

父版本 5f5c1eb144bdc414b08fc22067d52203a4292c37。冻结 joint_direct，开发评价仅使用 new_mission。保留 Mission 26→50、20 ms、D2、原加权 L2、GPU0、原采样及学习率、8000 步和 17/23/42 种子。

E1 比较两种解释。若末步修正仍对过渡区残差有预测力，延续它可同时降低退出闭合误差并保持精度。若修正仅在近端有效，延续会增加状态误差。预先固定 200–300 ms 的三次 smoothstep，以训练留日评价整段，再读取开发结果。220、240、260、280 ms 分别延续末步的 .896、.648、.352、.104。逐架 RMSE 后等权汇总日期和种子。

E7 以实测速度对实测位移进行无模型核查。确定模型和标签合同后执行八格消融、等容量 MLP 和整体扩宽，再统一评价基线、外折、分组、层级配对 bootstrap（2000 次）、机制波形和推理成本。测试需另行确认。

## 复现入口

指定解释器为 /home/zn/anaconda3/envs/flap-train-gpu/bin/python。以下脚本均在本目录运行；物理 GPU 编号与训练代码保持一致。原始输入来自同提交的 ../mission_output/archive，日期窗口及 D2、时钟沿用原注册数据。

1. transition.py、mechanism.py、boundary_ci.py 完成冻结回放、逐轴修正和唯一预设退出方案；closure.py 对开发清单中的实际 ULog 做无模型核查。
2. fit_final.py B AB BC mlp 执行缺失三格和普通非线性头，run_remaining.py 执行扩宽共享 TCN、普通基线和外折。复用模型及预测的映射见 evaluation.py。全量与折内数据的权重、日志及预测按模型、种子、折分别命名。
3. freeze.py 保存最终部署预测。evaluation.py 接收 experiment_manifest.csv 中的开发 arm；外折调用带 --folds，arm 为 Full P0 P2 V2 wide。audit.py 校验原合同、折内统计、预测回放和未来参考前缀隔离；manifest.py 输出初始类别、实际结果与状态。
4. conditions.py、harmonics.py、history_taps.py、paired_statistics.py 生成条件分层、离线谐波投影、历史读出分项和层级配对区间。archive_curves.py 汇集训练损失和已保存中间检查点的开发评价。
5. benchmark.py、simple_cost.py 在空闲 GPU0 和固定单 CPU 核上顺序计时。paper.py、extra_figures.py、local_wave.py 生成矢量、预览及 LaTeX。表中 Base/C/AC/AB/BC 分别对应 P0/C/A+C/A+B′/B′+C；MLP 是整网基线，mlp 是 B′ 的匹配容量读出。

普通 Transformer 与原版上下文 GRU 通过 continue_baselines.py 从历史 4,800 步检查点继续原 Adam、采样计划、日程和 RNG。trace_training.py 专为缺失的开发曲线重放 seed 17（Full、扩宽 A+C、普通非线性头和四种基线），只在 8,000 步物理预测与原始正式档案一致时记录曲线；不用中间结果重新选点。
