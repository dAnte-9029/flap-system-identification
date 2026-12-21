# V24 训练前方案
固定 5236fa36a4c1c23d9ad3acd200df7f9ab3e4833e，交接 3d367b20ddc4bdc8a8952f2abbc9d0f74b73ef47。
训练 Mission 12 日 73 架 32086 窗，开发 new_mission 5 日 34 架 15727 窗。26 点历史，20 ms 网格，50 步。以下 SHA256 按 V22 记录逐一核实，有序键为 key、idx、t_us、date、flight。
- train_phase.npy,de19413f1a568924085e64f3cd8f7af8e2f901bff1539010ea4fa01fc9860002
- train_y.npy,ea65f844e66febd4f1b225b80fac52caed65ce4f7abf618a890e4f9ecf8cd115
- train_u.npy,50be1f9f4c91aa14c285bd7968bb228c21f7f1841565a9695bc0ad0183120397
- train_ordered_keys,bde496df27833884f35c0d71c3c2edc143db62bb299959e4cfced46824f298f7
- dev_phase.npy,63b983f350ca252d55f367becba9609601b3f60fec12769cd09c41c5afbd80df
- dev_y.npy,6c50ab17d4b5e3ea6ec39da6cabfcdbea866a9593c202bc1758a1d5de34c21dc
- dev_u.npy,ee8a2d2d519cb0d52da4cc95444705391b13ccaa1401e6b8daaafd5002f825dd
- dev_ordered_keys,1b35f9fe809a411fc6f7e0fa6b1c2bd5b311e2460c010dc87c4d469ea586ff33

A 只重放 W/F/F4。若 W 闭合尖峰来自左边界，40/60/100/180/340/660 ms 附近应有层间突变，尤其后四峰随首 token 重复或零前缀 m=1/2 左移 20/40 ms，相关层首值填充改变切换及传播。逐架先算 321 梯形闭合 RMSE C (mrad) 和中心减邻均 P。检查原位、目标及两侧一格 C 极大值、实测与参考，重叠或边缘不强判，另看 500 ms、20–100 速度和 120–200 p/q。先开发后已有三折逐折未见日期，单层及全层填充仅开发。无一致干预证据不归因。
B 只新增 S4 (F4 初始化，M4 静态，D₄ 长门 T3)，原 W 零填充，D2/P2、优化和批量同 V23，17/23/42 固定各 8000 步。主窗 120–200 ms p/q 物理 RMSE，辅以直接 MSE、逐步和全域、V22 两拍实测相位离线分解。J_static=(WD4−S4)−(WD−S24)，J_advance=(S4−F4)−(S24−F)，两者和为 J_total。只有推进交互可靠为正并有同步项支持才判优势增加。单边改善只支持该条件有用。检查逐日剔除。
两项均先配对架次种子，种子等权、日内等架、日期等权，scores.boot RNG 20261202 日期再架次嵌套 4000 次共抽，点态 95% 区间。禁封存集和额外训练。
