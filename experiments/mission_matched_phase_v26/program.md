# Mission V26 训练前方案 v1
交接 0dbd654e122d5d6d54c304c95bffee5b3e4391a3，父提交 93ac42a49c1e39f7174ec5f0c4392347a4dc6492。
检验在同信息同容量下显式旋转是否改善 p/q，以及共享 D 后优势是否更大。若原差由相位差信息缺口主导，补齐后 R 应衰减；若给定表示有益则 R 仍为正。只有直接配对的 J_matched 可靠为正才判共享增益更大。无等效界。
训练 Mission 12 日 73 架 32086 窗，开发 new_mission 5 日 34 架 15727 窗。26 点历史，20 ms 网格，50 步。以下 SHA256 按 V22 记录逐一核实，有序键为 key、idx、t_us、date、flight。
- train_phase.npy,de19413f1a568924085e64f3cd8f7af8e2f901bff1539010ea4fa01fc9860002
- train_y.npy,ea65f844e66febd4f1b225b80fac52caed65ce4f7abf618a890e4f9ecf8cd115
- train_u.npy,50be1f9f4c91aa14c285bd7968bb228c21f7f1841565a9695bc0ad0183120397
- train_ordered_keys,bde496df27833884f35c0d71c3c2edc143db62bb299959e4cfced46824f298f7
- dev_phase.npy,63b983f350ca252d55f367becba9609601b3f60fec12769cd09c41c5afbd80df
- dev_y.npy,6c50ab17d4b5e3ea6ec39da6cabfcdbea866a9593c202bc1758a1d5de34c21dc
- dev_u.npy,ee8a2d2d519cb0d52da4cc95444705391b13ccaa1401e6b8daaafd5002f825dd
- dev_ordered_keys,1b35f9fe809a411fc6f7e0fa6b1c2bd5b311e2460c010dc87c4d469ea586ff33

旧 S24/F24/S4/F4 取 V21 M14M4_T3、M14M10_T3、V24 S4、V23 F4 完整训练开发预测。对应新增 S24d/F24d/S4d/F4d。原模板从头构造后保留原张量，H 第一层末尾补 8 个全零可训练列，不消耗随机数。H 输入为 48 列静态或正向旋转系数、原 23 列条件、P2 相对起报相位差一至四阶余弦再正弦。79→32→2 共 2626，整网 127925 或 88085。保持 W、D、原门、D2/P2、参考前缀和 T3。fit21 三种子 17/23/42，每组每种子 8000 步，12 次共 96000 步固定末步，短调试每成员 3 步后重建。
主窗 120–200 ms 五点分别评 p/q 物理 RMSE。各预算 A=S−F，R=Sd−Fd，U=S−Sd，V=F−Fd，A=R+U−V。J_old=A4−A24，J_matched=R4−R24=(S4d−S24d)−(F4d−F24d)。检验 J_old−J_matched=(U4−U24)−(V4−V24)。直接物理 MSE 同算。逐架种子内配对、种子等权、日内等架、五日等权，scores.boot RNG 20261202 日期再架次共抽 4000 次，点态 95% 分位，删日直接重算。另报 V24 全时段、逐点、退出和 V22 时间加权首二拍（实测相位仅评分），首拍同步为辅助。
初值、采样、配对 Ψ、静态跨步、T3 隔离、尾段严格相同。旧表 1e−8、统计 1e−7、时钟 1e−5、前缀 1e−6、物理重放 6e−5。静态复数 3e−6、旋转及反演 2e−5、Ψ 直接双精度 5e−6、标量时钟 Ψ 2e−5。清零和非零读出隐藏/输出/梯度 3e−5，独立解码 atol 3e−5 rtol 1e−5，Bernstein 系数 5e−8、行和 2e−7、输出偏置及梯度 3e−5。RMSE 2e−6、MSE 1e−9、闭合 .001 mrad、配对恒等式 1e−14、能量与独立最小二乘 1e−12。不可比则停止记录，不放宽标准。不访问封存，不做折训练或额外实验，提交推送后停止。

## 实现修正
训练前首次日期对账中，积分速度误差列以 float32 聚合，最大差 1.904e−8，超过 1e−8。改为 V24 原始的逐架表先转 float64 再汇总，保持指标与容差，复算通过。其余最终指标使用同一双精度聚合。
