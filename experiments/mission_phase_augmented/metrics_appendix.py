"""Render the per-axis and vector RMSE tables for both checkpoints."""
import pandas as pd
from models import CFG, RESULT

COLS=['roll','pitch','v_frame_x','v_frame_y','vD','p','q','r','v_vec','w_vec','position_vec']
NAMES=['滚转','俯仰','前向速度','右向速度','vD','p','q','r','三维速度','三维角速度','积分位置']


def main():
    summary=pd.read_csv(RESULT/'summary.csv')
    lines=['# 两档训练预算的全轴预测误差','',
           '每格为种子和架次等权的 RMSE。姿态用 rad，速度用 m/s，角速度用 rad/s，位置用 m。水平速度为起点航向局部坐标。三维量为向量误差范数的均方根。','']
    for step in CFG['checkpoints']:
        for label,horizon in [('全时域','wave'),('0.2 s','200ms'),('0.5 s','500ms'),('1.0 s','1s')]:
            lines.extend([f'## {step:,} 步 · {label}','','| 模型 | '+' | '.join(NAMES)+' |',
                          '|---|'+'---:|'*len(NAMES)])
            for _,row in summary.query('step==@step and horizon==@horizon').sort_values('model').iterrows():
                lines.append('| '+row.model+' | '+' | '.join(f'{row[k]:.5f}' for k in COLS)+' |')
            lines.append('')
    (RESULT/'axis_metrics_zh.md').write_text('\n'.join(lines).rstrip()+'\n')


if __name__=='__main__':
    main()
