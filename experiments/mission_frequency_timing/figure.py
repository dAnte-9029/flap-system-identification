"""Plot the analytic step, measured feedback contribution and frozen phase comparison."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent/'results'
plt.rcParams.update({'font.family':'Noto Sans CJK JP', 'axes.unicode_minus':False,
                     'font.size':10, 'axes.spines.right':False,'axes.spines.top':False})
fig, (step, lag, phase) = plt.subplots(1,3,figsize=(13.1,4.3), layout='constrained')
curves = pd.read_csv(out/'frequency_steps.csv').query('amplitude==.0436')
for name,label,color in [('thrust','三抽头','#994102'),('pure_delay','纯延迟一阶','#006f71')]:
    points = curves.query('model==@name')
    step.plot(points.t_s, points.delta_hz, label=label, color=color, linewidth=2)
step.axhline(0,color='0.65',lw=.8)
step.set(xlabel='阶跃后时间（s）',ylabel='预测扑频变化（Hz）',title='推力指令 +0.0436 的模型响应')
step.legend(frameon=False)

cov = pd.read_csv(out/'tecs_lag.csv').query("term=='height_feedback'").sort_values(['split','flight'])
for split,label,color in [('train','训练','#457b9d'),('validation','验证','#006f71')]:
    subset = cov.query('split==@split')
    lag.scatter(subset.signed_cov_share*100,[f[5:8]+'/'+f.split('/log_')[1][:2] for f in subset.flight],
                color=color,label=label)
lag.axvline(100,color='0.65',lw=.9,ls='--')
lag.set(xlabel='垂速反馈占有符号协方差的比例（%）',ylabel='日期 / 架次',title='历史峰值时滞下的俯仰参考')
lag.invert_yaxis()
lag.legend(frameon=False,loc='upper left')

q = pd.read_csv(out/'q_metrics.csv').query("head=='frozen_v3' and step==3200")
cases=['D','grid_count','q_count','q_integral']
for _, pair in q.pivot(index=['flight','seed'],columns='case',values='q_rmse').iterrows():
    phase.plot(np.arange(4),pair[cases],color='#b1c9cc',lw=.8)
phase.plot(np.arange(4),q.groupby('case').q_rmse.mean().loc[cases],color='#006f71',
           marker='o',lw=2,label='三种子、四架次等权')
phase.set_xticks(range(4),['网格\n保持','网格\n计数插值','陀螺时刻\n计数插值','陀螺时刻\n扑频积分'])
phase.set(ylabel='q 全段 RMSE（rad/s）',title='四种未来相位 Oracle')
phase.legend(frameon=False)
fig.savefig(out/'diagnostics.png',dpi=175)
