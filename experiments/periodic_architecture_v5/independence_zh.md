# 封存测试身份与项目级独立性审计

**V-A 审计未通过项目级独立性条件。** 注册的两个主采样日期共有 28 个飞行片段，每个片段的原日志 SHA-256 和路径均命中一次已完成的模型性能评价。正式测试新协议的合格窗数仍未知，但无论有多少窗，其来源都在这 28 份已暴露日志中。沿用原划分；V-B 审批状态为关闭。[审计状态](results/audit_status.json) · [33 个逐片段匹配结果](results/audit_flights.csv)

|测试日期|注册飞行片段 / 唯一日志|原生采样组|历史模型性能评价|本协议的独立性判断|
|---|---:|---|---|---|
|2026-09-08|6 / 6|50 Hz|6/6 按 SHA、路径和逐架评分身份命中|主采样候选均已暴露|
|2026-09-19|22 / 22|50 Hz|22/22 同样命中|主采样候选均已暴露|
|2026-10-13|5 / 5|10 Hz|查及记录中只确认构建 QA 和保护身份|既有六轴主采样规则排除；超出本次记录的使用史未确定|

### 已确认的暴露途径

1. **注册与构建。** 数据合同按日期、日志及物理飞行整体划分。训练 / 验证 / 测试分别为 122 / 39 / 33 个片段。构建报告和拆分清单明确记录封存数据曾用于结构和质量 QA。此次从既有元数据读取 SHA、飞行序号、日期与组别，按历史记录比对；没有重新读取 ULog 或测试采样表来计算 SHA。[注册合同](../../configs/data/velocity_rate_multistep_v1.yaml) · [历史质量报告](../../dataset/velocity_rate_multistep_v1/report_zh.md) · [拆分清单](../../dataset/velocity_rate_multistep_v1/split_manifest.json)
2. **历史模型评价与论文结论。** 提交 `6acb785` 中的 Paper Step 7 在 2026-09-22 完成。先以已登记 SHA-256 连接历史准入表，再验证路径相同、状态为 admitted，并与逐架指标表的飞行标识交叉核对。28/28 命中 B0、MLP 及 H1、H5、H13、H26 历史模型系列。旧协议两个日期分别有 871、3,202 个起点，不能作为本研究的 2 s 有效窗数。完成记录声明该次评价没有训练或调参。复核报告实际使用了这些评分来支持 GRU 与 MLP 的比较，并收窄了历史长度结论。这项暴露包含性能驱动的科学判断。[历史准入及 SHA](../../docs/analysis/results/paper_independent_test_v1/test_flight_coverage.csv) · [历史测试完成记录](../../docs/analysis/results/paper_independent_test_v1/completion.json) · [当时的结论与修订](../../docs/analysis/results/paper_independent_test_v1/review_report.md)
3. **后续数据充分性工作。** 数据充分性报告进一步引用已完成的留出日期评价，并按日期讨论激励覆盖以及补充激励的依据。模型性能复核、覆盖统计和结构 QA 在本审计中分别登记。发现历史评价证据，不等同于证明本次 105 个权重使用了封存样本训练。[数据充分性报告](../../docs/analysis/results/september_data_sufficiency_v1/report.md)
4. **本系列的训练、归一化与选模。** 注册训练、验证与测试在日期和日志 SHA 上无交集。按 SHA:flight_index 比对，实际的 10,383 个训练窗、2,851 个验证窗均未命中 33 个封存身份。Phase II–IV 的 105 个权重按这些开发记录中预定的原生验证损失选出。本次审计未发现这 33 架用于本系列的训练、归一化、调参或选模。这个结果支持模型系列内的留出关系，也保留了项目研究者此前见过相关数据性能的事实。[精确窗口与分支身份核对](results/role_evidence.csv) · [冻结权重](results/frozen_models.csv)

### Mission 与其他跨日期研究

- Mission v1–v8 的源研究沿用 9 月 6 日的训练支持和 9 月 7 日的开发支持。核对了冻结到 `acc876a` 的早期、诊断、相位增强、相位优化、目标优化逐架输出中的日志标识；v9 另记录了原训练/开发架次与新日期的区分。没有命中实验登记的 33 个测试飞行。[Mission v9 的历史支持说明](https://github.com/dAnte-9029/flap-system-identification/blob/14f0f5a53668e615d83b27e4a256f19ca3e828dd/experiments/mission_cross_date/report_zh.md)
- Mission v9（`14f0f5a`）在读取遥测前保护三个日期。身份册中 33 个 SHA 都标为 protected，共有 39 条匹配路径记录，含别名；113,031 条窗口清单记录和 19,136 条逐架指标记录与测试身份均无交集。Mission v10（`df5c14e`）的 12 个训练日期、6 个开发日期均避开这三个日期。对其实际窗口清单的日期、日志和 SHA 做了第二次核对，重叠为零。近期 Mission 系列的保护措施没有消除更早的项目级暴露。[v9 预定保护规则](https://github.com/dAnte-9029/flap-system-identification/blob/14f0f5a53668e615d83b27e4a256f19ca3e828dd/experiments/mission_cross_date/program.md) · [v10 精确提交与清单核对](results/role_evidence.csv)
- 在 PACLD 跨日期 A2（`ee1faa2`）的训练身份、验证日期记录，以及固定三折控制加权试验（`d8181c2`）的留出逐架表中，也未检出测试身份。所有使用的角色表、字段、Git 提交和交集计数均可复查。[核对表](results/role_evidence.csv)

### 审计边界与可用数据

冻结时枚举了本地 201 个分支与远端跟踪引用，覆盖 125 个不同的引用提交。对可达历史的研究报告、协议、配置等 859 个文档对象检索日期、已登记的 ULog 名及 SHA，44 个对象命中，再对相关角色清单进行精确连接。日期文字本身不会被计为模型暴露。此范围无法证明私人实验、未提交产物、外部仓库或未留任何记录的活动从未使用过这些数据。[引用快照](results/audit_refs.csv) · [命中文档及 Git 对象](results/document_identity_hits.csv) · [审计程序](audit_history.py)

按本轮冻结的总体和采样要求，**可确认为项目首次性能评价的主采样候选为 0**。10 月 13 日的 5 个片段不能补足六轴主采样总体。即使后续另行授权将已暴露的九月日期作为“本模型系列留出集”复评，其证据等级也需公开标注。要主张此前未用于项目性能决策的独立验证，目前缺少满足相同合同且具有可核实使用史的主采样飞行。本轮未删改或重新分配任何片段。
