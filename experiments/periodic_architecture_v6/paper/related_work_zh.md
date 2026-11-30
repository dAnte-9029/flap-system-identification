# 定向文献核查与论文定位

截至 2026-11-30，**历史初始化与多步拟合时域的交互已有直接先例**。最接近的是 Forgione、Mejari 和 Piga 的拾放机构实验，其图 11–12 联合展示不同估计器、历史估计窗和拟合窗的效果。扑翼领域也已有同时利用翼拍平均与拍内运动的实飞辨识和状态估计。本文可以直接检验的缺口更具体：在相同慢变六轴目标与显式慢变起点下，给预测网络保留原始运动历史所带来的误差变化，如何随训练时域和架构而变。本次核查的原始文献中，尚未找到具有这组对照且报告架次配对效应的研究。[Forgione 等，图 11–12](https://arxiv.org/pdf/2206.12928) · [Qian 等，2026](https://ieeexplore.ieee.org/document/11349694/)

## 最接近的原始实验

|研究与证据位置|作者实际检验的问题|与本研究的交集、剩余问题|
|---|---|---|
|Forgione、Mejari、Piga，作者全文，表 1、3，图 6、11、12。[原文](https://arxiv.org/pdf/2206.12928)|Wiener–Hammerstein 和拾放机构两个基准分别训练 768、432 个配置。全因子设计包含初态估计器类型、估计段长度、拟合段长度。拾放实验中短估计段与短拟合段组合下，学习型估计器仍可实现较高 FIT，零或随机初始化表现较差。|已有系统的历史利用方式与多步监督交互分析。该设计改变隐状态初始化或历史长度。本文固定可观测慢起点、历史节点与目标，改变输入的拍内内容，在相同 2 s 输出上量化差中差。|
|Beintema、Schoukens、Tóth，Automatica 2023，§5.4、§5.6，图 3、4、6。[出版全文](https://research.tue.nl/files/306054248/1-s2.0-S0005109823003710-main.pdf) · [作者实验笔记本](https://github.com/GerbenBeintema/encoder-automatica-experiments/blob/ee6b6648692302544d9fd3c961278d9db689304f/SUBNET-simulation-study.ipynb)|在历史输入输出上训练状态编码器，以截断轨迹计算仿真损失，分别研究损失截断长度和历史滞后窗。展示了起点估计误差的暂态行为。|已有时域选择依据，也给出了可能机制。两组图分别改变拟合长度及编码窗长。本文关注固定窗长的信号内容和监督长度的受控交叉。|
|Armanini 等，JGCD 2016，实飞辨识全文，平均、时变模型与合成仿真。[论文及出版信息](https://portal.fis.tum.de/en/publications/time-varying-model-identification-of-flapping-wing-vehicle-dynami/)|用自由飞行光学数据建立平均力、力矩模型和拍内三阶傅里叶模型。组合后可改善对飞行的表征，机动期间的耦合仍限制模型。|已有针对扑翼运动时间尺度的实验。本文考察相同条件预测任务中的神经网络学习行为。原论文的分量是模型中的气动力、力矩，本研究残余是测得六轴状态减去因果平均。|
|Qian 等，IEEE TIE 2026，§III、实验图 7–12、表 II。[期刊](https://ieeexplore.ieee.org/document/11349694/) · [作者预印本](https://arxiv.org/abs/2504.20809)|实飞 MARG 信号的周期模式用 GPR 学习，经补偿的测量送入 EKF。比较原始测量、最近一拍平均、滤波和所提方法，评估姿态、运动估计及振荡重构。文中说明居中一拍参考需要未来样本。|直接涉及拍内观测、平均与保留瞬态。本文关注给定未来实录控制的自主递推，使用因果拍均值作为共同目标，专门改变训练时域。状态估计误差与本研究的未来时段预测误差度量不同。|
|Lee 等，IROS 2018，出版者摘要。[IEEE](https://ieeexplore.ieee.org/document/8594387)|用实飞数据及控制输入学习扑翼动力学，用模型执行预测控制并作硬件验证。|已存在实飞机载动力学的神经预测模型。此处仅核对摘要，输入滤波、训练展开及消融细节未知。|
|Hoff 等，RSS 2020，§V–VI。[会议全文](https://roboticsproceedings.org/rss16/p043.pdf)|用测力台与自由飞行数据校准已有蝙蝠机器人的动力学模型，以长程运动预测评估跨尾翼设置的效果。|说明扑翼实飞长程预测早有实证研究。该实验采用结构化动力学参数拟合。|
|Benechehab 等，2024，作者公开论文。[论文](https://arxiv.org/abs/2402.03146)|以不同未来步的加权误差训练同一个单步动力学模型，考察测量噪声对收益的影响。|观测质量会改变多步目标的表现。其人工加性噪声有已知定义；本研究的残余同时包含真实快速机动、翼拍振荡和测量噪声。|
|Caetano 等，2013，实飞测量和辨识。[出版者摘要](https://journals.sagepub.com/doi/10.1260/1756-8293.5.4.273)|使用光学轨迹重建和翼拍平均假设，辨识 DelFly II 的线性气动模型。|已采用扑翼平均来建立低频动力学，本文考察选择该目标对五种网络相对性能的影响。|

另外核查了 Qian 等的扑翼三维轨迹跟踪研究（以数值仿真评价 GPR 学习与控制），以及 Li 的谱残余工作（由期望气动力轨迹反求翼运动，预印本）。前者用不同的验证介质，后者反转了输入与目标，两项均未提供这里所需的实飞机体六轴预测对照。YAC 2026 会议程序列有 *Distilling Slow Components with Residual GRU in Flapping-Wing Oscillating Attitude Estimation*，本轮仅由主办方程序核实报告题名；该项留下全文待核标记，未用题名推断其训练协议。[Qian 等，ROBIO](https://doi.org/10.1109/ROBIO58561.2023.10354886) · [Li，作者摘要](https://arxiv.org/abs/2609.38730) · [YAC 主办方程序](https://www.caayac.org.cn/wp-content/uploads/2026/05/2026%E4%BC%9A%E8%AE%AE%E7%A8%8B%E5%BA%8F%E5%86%8C.pdf)

## 检索与证据边界

检索把“历史”拆为估计器类型、历史长度、原始或滤波表示，把“时域”拆为训练拟合段、测试递推跨度以及规划时域。纳入近邻研究的依据是能辨认其观测、目标、训练或评价操作。分别检索了以下路线，并用 Hoff 等与 Qian 等的文献线索回查邻近工作。

|路线|执行过的查询示例|定位|
|---|---|---|
|系统辨识与实测历史|neural system identification initialization encoder lag order multi step loss training horizon jointly ablation SUBNET truncation history length|复核 Forgione 与 Beintema 的正文图表和作者实现|
|交互与替代解释|system identification neural dynamics multi step loss rollout horizon input history representation filtering multi step loss noise horizon|辨别损失展开、噪声水平及长程评价|
|扑翼辨识|flapping wing system identification time averaged time periodic free flight flight dynamics data driven DelFly wingbeat averaging frequency multi step neural|定位平均模型、时变模型、拍内运动和长程飞行验证|
|反向查近邻|high-frequency residual history low frequency dynamics prediction raw filtered features system identification multiscale slow dynamics wingbeat residual history ablation vertical velocity GRU TCN flapping wing|补检谱残差、慢分量估计、真实飞行动力学|
|题名与引文回查|Learning-based Path Tracking Control；Learning Periodic Patterns and Developing Internal Models；Distilling Slow Components with Residual GRU|核对最接近的已有扑翼神经预测和状态估计研究|

自动检索快照 `20261130T051148Z-3b03e00cd9c8` 有两篇从定向回查恢复的论文。OpenAlex 广检因当日额度（HTTP 429）失败；该快照没有完成全库召回。为补足召回，独立执行网页与学术搜索，优先核查作者全文、实验仓库、IEEE/会议出版页面、代尔夫特及埃因霍温大学机构库，并比对本地原始 PDF。此处给出逐项核查到的设计，覆盖以英文检索及可取得的论文为主。尚不足以声称国内外从未发表等效设计，也无从由不完全检索计算文献比例。[自动快照](research/literature/20261130T051148Z-3b03e00cd9c8/report.md)

作者实现亦能交叉核对。Forgione 拾放实验的全因子脚本逐项列出拟合段 64/256/512、估计段 10/40/100，以及 FF、LSTM、ZERO、RAND。Beintema 的实验笔记本分别生成图 3–4 与图 6。该核查读取实现与配置；引用的效果来自作者论文。[Forgione 实验表生成代码](https://github.com/forgi86/sysid-neural-estimator/blob/7473be56be61b53f4e035db6c41cf4efbdc8cff3/examples/pick_place/does/doe1_plan.py) · [Beintema 实验笔记本](https://github.com/GerbenBeintema/encoder-automatica-experiments/blob/ee6b6648692302544d9fd3c961278d9db689304f/SUBNET-simulation-study.ipynb) · [两篇论文的全文与实现核查](research/literature/20261130T051148Z-3b03e00cd9c8/fulltext-evidence.json)

稿件可将贡献表述为：在一个原生观测、按飞行分组的实飞队列上，量化翼拍平均运动历史、训练时域与递推架构对同一慢运动目标的交互作用，并用等容量、同慢历史起点的残余通道对照检验附加信息。这项贡献取决于配对估计和适用范围；任何跨新日期结论都要在相应队列具有实际评价后另写。
