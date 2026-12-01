# Phase IX 研究程序

在本目录使用 `/home/zn/anaconda3/envs/flap-train-gpu/bin/python`。权重、预测、限定航次的数据源投影及原生轨迹缓存由 V8 archives 接口定位。V7、V8 源码和既有结果只读，输出均在 V9。

1. 独立运行 ../periodic_architecture_v8/verify.py、validate_release.py、check_history_inputs.py，分别记录到 logs/v8_*.log。运行 freeze_inputs.py，比较 132 个冻结成员和 V8 身份表，核查已授权源投影及 54 个选模记录。
2. E6 与 E7 的共同连接键是 population、flight、window、axis。E6 使用 V8 全窗定义，E7 在各自时钟的完整合格拍上重算全部投影。所有组间贡献比较均须使用相同观测点。E7 的阶数、自由度与两个低阶／跨样点检查见 e7/protocol.md。
3. 对两个数据集分别执行 middle.py POP DEVICE。三个入口复用 V8 逐步诊断、原生读出和历史梯度，适配层只替换成员迭代及输出位置。原 V8 的三种子、归一化、数值一致性断言和内存更新顺序原样运行。每批自主输出与历史轨迹逐元素比较，精度容限为原 V8 的绝对 2e-4、相对 1e-4。E8 另以 V7 同航次原生 MSE 验证共同评价口径。
4. e8_stats.py 从 V8 读取短长监督结果，只从 V9 读取 1 s 诊断。模型先在窗口内、航次内评分，固定种子平均后整航次重抽；同一抽样用于三个时域。附表含相邻两段的同航次差及区间、各自监督边界处的描述性 MSE。绝对历史差距以种子与航次平均后的 C2−C3 取绝对值，在每个 bootstrap 副本内重算。不同评价长度之间的误差大小不作为监督时域效应。
5. 原生运动层的误差以 (m/s)² 或 (rad/s)² 计；干预曲线为 20 ms 节点而非原生样点。梯度质量与扰动使用冻结归一化，95% 后缀为节点数。每个 POP 单独出图并估计区间；结果条件于三个固定种子。论文解读见 report_zh.md。

运行 e8_trends.py 输出相邻时域变化的方向与区间，e8_interaction.py 检验 TCN 与 GRU 的配对交互。check_forecasts.py POP DEVICE 通过冻结模型的正常入口逐值核对 18 个新增诊断成员。check_e8.py 验证配对、不变支持和结果覆盖，release.py 编译每份 LaTeX 表格、检查 PDF 中的栅格图像、读取结果表并保存 results_inventory.csv。E6 与 E7 的分项方法和交付入口分别见 e6_zh.md、e7_zh.md。
