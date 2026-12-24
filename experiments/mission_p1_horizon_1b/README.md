# Mission P1 · 1B

[中文报告](report_zh.md) · [锁定方案](program.md) · [配置](config.json) · [预列比较](primary.csv) · [主图](main.png) · [旧段图](old.png)

## 复现边界

固定父版 9f2e842f543183297def2e298b484173aae8a404。使用原项目 Python 和原服务器已核验来源，版本见 runtime.json。需项目根目录、父版对象、V25 sources 中指定的 train 清单与 y/u/phase、相应 73 份 V9 网格、三个 seed 17 归档、2A 只读 grid/locked/clocks 与 1A 只读 verified/roster/clock/d/inputs。只静态解析归档时钟，不执行旧模块。assets.py 沿用父版 1A assets.py 与 construct.py 的核验和历史准入逻辑，增加八维重建和段连续性检查。1A 模板只在评分后查风险量级。

正式运行目录为项目相对位置 `outputs/mission-p1-horizon-1b/`，其 `local/` 留存选窗、分解、预测等私有中间量，不提交。复现须另获计算授权，将本目录的 Python、program.md、config.json、plan.sha256 放到全新专属目录，保持仓库根为工作目录。用项目解释器禁用字节码，单次前台 batch 运行该目录 run_1b.py，隐藏 GPU，保留断言，禁止覆盖旧 local。脚本检查方案和版本，以 10 个单线程进程按折步并行，先核验、拟合并写入完整 locked.npz，再由 score.py 统一读回评分。smoke.py 是临时目录合成流程检查，依赖父版模板汇总表。未安装依赖，项目无 sklearn，使用预定 RBF 核岭，无树随机性。双精度计算，汇总表保留 12 位有效数字，极小差以未舍入结果判方向。

## 查询

- risk.csv 每行一个估计器、对照、臂、轴和时段，含宏 MSE、宏 RMSE 和 12 个日期 MSE。日期列按日期排序，折见 coverage.csv。数字时段为 ms，all 全域、near/mid/far 依次为 20–200、220–500、520–1000，end 为 1000，first/second 为首两拍，bias/centered 为远段逐窗时间均值平方与去均值均方。template.csv 是父版 TS 全域 A。
- effects_main、effects_old、effects_sensitivity 分别给主集、扩展历史、岭敏感性。raw 为 MSE 差，scaled 为除以该设定同轴全域 B 的比值（old 用 BL，short 和 form 共用主 B，change 项用对应敏感性 B）。xy 用水平两轴和除以两轴基线和，q-p 先各自缩放。pct_left 是相对该时段左臂的百分数，变化量和无单一左臂时留空。lo/hi 为日期百分位，fold 为折均，positive 为严格正日架数，omit 为冻结预测删日范围。paired 同名表给逐日差，含所有时段与变化，逐步主集和旧段列原量，其他逐步差可由 risk 还原。单日影响可用 (12×mean−当日值)/11 复核。
- 主集 VH、VL 见报告。H/L/joint 为 B 减 BH/BL/BLH，I 为 VH−H 或 VL−L，P 为 C−CP，clock 为 CP−B，raw 为 B−BR，extra 为 BLH−BLHR，vsRaw 为 BR−BLH。旧段 new/old/replace/recent 依次是 BLO−BLHO、BLH−BLHO、BLO−BLH、BL−BLH。form 的 rotation、quadrature 和 inphaseH 分别为静态减旋转、仅同相减完整、BL 减仅同相。held/short/weak/strong 对应固定参考、16 点分解、弱或强正则，change 为该设定条件增益减主岭增益。
- coverage 给逐架 TS 与旧段支持，flight 按清单首现顺序匿名编号。min/max/gap_s 为秒间隔最小、最大、均值，随后各列为成对起报绝对差均值，参考取 u[26]。quality 给两种窗口的设计质量，repeated 为同窗相邻值完全相等比例，bad_mse 为 cond>100 的重构平方误差对全窗平均的贡献。counts 按臂折给步数、拟合与评价窗、去常数前列数。checks 给最大绝对残差，身份、支持及遮蔽检查由断言执行。
