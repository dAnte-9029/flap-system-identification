# Mission V23 训练前固定方案

基线 b15363fd0d8113e8bd586a81c34f01896e07a9a7。原 W、WH、WD、F 分别取 B1、V22 WH、M14M2_T3、M14M10_T3。仅 WD4、F4 从头训练 17、23、42 各 8000 步，固定终点。V21 T3 长门、八轴归约、D2、P2、采样及优化不变。冻结历史和条件的定义，保留 248 维时变输入。唯一改动为 24 套独立仿射变成四套全零初始化仿射的固定三次 Bernstein 组合。s=k/25，k 从 1 到 24，范围 .04–.96，系数为 (1−s)³、3s(1−s)²、3s²(1−s)、s³。权重偏置均共享。H 保持 16 点四阶 P2 旋转与原读出。

训练 Mission 12 日 73 架 32086 窗，开发 new_mission 5 日 34 架 15727 窗。26 点历史，20 ms 网格，50 步。以下 SHA256 按 V22 记录逐一核实，有序键为 key、idx、t_us、date、flight。
- train_phase.npy,de19413f1a568924085e64f3cd8f7af8e2f901bff1539010ea4fa01fc9860002
- train_y.npy,ea65f844e66febd4f1b225b80fac52caed65ce4f7abf618a890e4f9ecf8cd115
- train_u.npy,50be1f9f4c91aa14c285bd7968bb228c21f7f1841565a9695bc0ad0183120397
- train_ordered_keys,bde496df27833884f35c0d71c3c2edc143db62bb299959e4cfced46824f298f7
- dev_phase.npy,63b983f350ca252d55f367becba9609601b3f60fec12769cd09c41c5afbd80df
- dev_y.npy,6c50ab17d4b5e3ea6ec39da6cabfcdbea866a9593c202bc1758a1d5de34c21dc
- dev_u.npy,ee8a2d2d519cb0d52da4cc95444705391b13ccaa1401e6b8daaafd5002f825dd
- dev_ordered_keys,1b35f9fe809a411fc6f7e0fa6b1c2bd5b311e2460c010dc87c4d469ea586ff33

主窗固定 120–200 ms 的 p、q 物理 RMSE，另从平方误差直接算 MSE。报告全八轴、速度、角速、位置积分、闭合及相邻增量，各 20 ms 及 V21 全时段。L0=WD4−WD、LH=F4−F 正为退化，G24=WD−F、G4=WD4−F4 正为改善，J=L0−LH=G4−G24。先看绝对代价，另报宏均值之比及差。按架次种子配对，种子等权，日期内等架、日期等权。V21 RNG 分层 4000 抽，逐次重算比值及差，取 95% 点态区间。列五日和剔除各日均值。V22 实测相位仅作离线两拍能量分解及去趋势敏感性，冻结 D/H 拆项只解释适配。

若 L0 正、LH 较小且 J 区间下界为正，支持 H 缓解本次压缩，结合首拍同步项判断集中程度。若两者代价都小只支持本方案可行。两组均受损时定位损失，即使 J 正也报告 LH。无等效界，不把跨零判为等效，不据此断定 24 套必需或归因于旋转本身。不选模、不留折、不读封存测试。
