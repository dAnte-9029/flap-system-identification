# 文献检索报告

neural system identification state estimator fitting horizon

运行 `20261130T051148Z-3b03e00cd9c8` · 2026-11-30T05:11:48.257611+00:00 · 状态 **READY_FOR_SCREENING**

覆盖验收 **FAILED**
- q1 · neural system identification state estimator fitting horizon：HTTP 429，请检查 API 访问权限或额度 (daily_budget)，Retry-After 67704s
- q2 · flapping wing system identification wingbeat averaged free flight prediction：OpenAlex 当日额度已耗尽，本次未再发起请求
- q3 · raw filtered history multistep loss neural dynamics forecasting：OpenAlex 当日额度已耗尽，本次未再发起请求
- q4 · Does the effect of raw versus wingbeat-averaged motion history on a common slow flight-dynamics target change with the multi-step training horizon?：OpenAlex 当日额度已耗尽，本次未再发起请求
- q5 · Learning neural state-space models: do we need a state estimator?：OpenAlex 当日额度已耗尽，本次未再发起请求
- q7 · Deep subspace encoders for nonlinear system identification：OpenAlex 当日额度已耗尽，本次未再发起请求
- q10 · doi:10.48550/arxiv.2206.12928：HTTP 403，请检查 API 访问权限或额度
- q13 · doi:10.48550/arxiv.2210.14816：HTTP 403，请检查 API 访问权限或额度
- topic · 所有主主题/关键词路径失败

## 确定性初筛 Top-3（实际 2 篇）

### 1. [Learning neural state-space models: do we need a state estimator?](<https://doi.org/10.48550/arxiv.2206.12928>) · 2022 · DOI `10.48550/arxiv.2206.12928`

优先级 51/100。发现路径 q6。

- 主题匹配词：estimator、fitting、identification、neural、state
- 可核查的机制线索：Machine Learning (cs.LG)、Artificial Intelligence (cs.AI)、Systems and Control (eess.SY)
- 比较价值：由DataCite 已知论文回查发现，可作主题对照
- 公开实现线索（unverified）：https://github.com/forgi86/sysid-neural-estimator
- 复现成本：有仓库线索，需核对归属与实现范围，数据获取条件待核实，算力预算未知

### 2. [Deep Subspace Encoders for Nonlinear System Identification](<https://doi.org/10.48550/arxiv.2210.14816>) · 2022 · DOI `10.48550/arxiv.2210.14816`

优先级 26/100。发现路径 q8。

- 主题匹配词：identification、neural、state
- 可核查的机制线索：Systems and Control (eess.SY)、Machine Learning (cs.LG)、FOS: Electrical engineering, electronic engineering, information engineering
- 比较价值：由DataCite 已知论文回查发现，可作主题对照
- 公开实现线索（unverified）：https://github.com/MendelXu/ANN、https://github.com/jingchenUSTC/ANN、https://github.com/ralampay/ann、https://github.com/dreamilk/ANN
- 复现成本：实现工作量待核实，数据获取条件待核实，算力预算未知

下一步用 review-packet 初筛，提交入围名单与暂定排序。

## 全部候选（按价值排序）

1. [Learning neural state-space models: do we need a state estimator?](<https://doi.org/10.48550/arxiv.2206.12928>) · 2022 · DOI `10.48550/arxiv.2206.12928` · 51 分 · q6
   主题匹配词：estimator、fitting、identification、neural、state。可核查的机制线索：Machine Learning (cs.LG)、Artificial Intelligence (cs.AI)、Systems and Control (eess.SY)。比较价值：由DataCite 已知论文回查发现，可作主题对照。公开实现线索（unverified）：https://github.com/forgi86/sysid-neural-estimator。复现成本：有仓库线索，需核对归属与实现范围，数据获取条件待核实，算力预算未知。
2. [Deep Subspace Encoders for Nonlinear System Identification](<https://doi.org/10.48550/arxiv.2210.14816>) · 2022 · DOI `10.48550/arxiv.2210.14816` · 26 分 · q8
   主题匹配词：identification、neural、state。可核查的机制线索：Systems and Control (eess.SY)、Machine Learning (cs.LG)、FOS: Electrical engineering, electronic engineering, information engineering。比较价值：由DataCite 已知论文回查发现，可作主题对照。公开实现线索（unverified）：https://github.com/MendelXu/ANN、https://github.com/jingchenUSTC/ANN、https://github.com/ralampay/ann、https://github.com/dreamilk/ANN。复现成本：实现工作量待核实，数据获取条件待核实，算力预算未知。

## 种子与检索覆盖

- q1 主题与关键词 · neural system identification state estimator fitting horizon · HTTP 429，请检查 API 访问权限或额度 (daily_budget)，Retry-After 67704s
- q2 替代方法路线 · flapping wing system identification wingbeat averaged free flight prediction · OpenAlex 当日额度已耗尽，本次未再发起请求
- q3 替代方法路线 · raw filtered history multistep loss neural dynamics forecasting · OpenAlex 当日额度已耗尽，本次未再发起请求
- q4 研究问题语义检索 · Does the effect of raw versus wingbeat-averaged motion history on a common slow flight-dynamics target change with the multi-step training horizon? · OpenAlex 当日额度已耗尽，本次未再发起请求
- q5 已知论文回查 · Learning neural state-space models: do we need a state estimator? · OpenAlex 当日额度已耗尽，本次未再发起请求
- q6 DataCite 已知论文回查 · Learning neural state-space models: do we need a state estimator? · 取回 1/1
- q7 已知论文回查 · Deep subspace encoders for nonlinear system identification · OpenAlex 当日额度已耗尽，本次未再发起请求
- q8 DataCite 已知论文回查 · Deep subspace encoders for nonlinear system identification · 取回 1/1
- q9 公开实现查询 · doi:10.48550/arxiv.2206.12928 · 取回 1/1
- q10 README 归属核查 · doi:10.48550/arxiv.2206.12928 · HTTP 403，请检查 API 访问权限或额度
- q11 公开实现查询 · doi:10.48550/arxiv.2210.14816 · 取回 0/0
- q12 公开实现查询 · doi:10.48550/arxiv.2210.14816 · 取回 4/260253（覆盖有限）
- q13 README 归属核查 · doi:10.48550/arxiv.2210.14816 · HTTP 403，请检查 API 访问权限或额度

### 覆盖限制

- 主题、语义及引用扩展来自 OpenAlex。已知条目可经 DataCite 精确补录。
- 初排前六额外核查 GitHub 仓库和 README；归属见各候选的证据等级，可运行性仍待验证。
- 分数衡量元数据支持的阅读优先级。数据准备、训练成本和论文结果需在原文阶段验证。
- q1 主题与关键词失败（HTTP 429，请检查 API 访问权限或额度 (daily_budget)，Retry-After 67704s），此路径覆盖未知。
- q2 替代方法路线失败（OpenAlex 当日额度已耗尽，本次未再发起请求），此路径覆盖未知。
- q3 替代方法路线失败（OpenAlex 当日额度已耗尽，本次未再发起请求），此路径覆盖未知。
- q4 研究问题语义检索失败（OpenAlex 当日额度已耗尽，本次未再发起请求），此路径覆盖未知。
- q5 已知论文回查失败（OpenAlex 当日额度已耗尽，本次未再发起请求），此路径覆盖未知。
- q7 已知论文回查失败（OpenAlex 当日额度已耗尽，本次未再发起请求），此路径覆盖未知。
- q10 README 核查失败（HTTP 403，请检查 API 访问权限或额度）
- q13 README 核查失败（HTTP 403，请检查 API 访问权限或额度）
- 未提供种子，施引、参考文献和同作者路径未执行。
