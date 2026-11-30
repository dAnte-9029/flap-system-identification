import pandas as pd
from engine import AXES,RESULTS,v7


def table(f,precision=4):
    def cell(v):
        if pd.isna(v): return '—'
        if isinstance(v,float): return f'{v:.{precision}f}'
        return str(v)
    return '\n'.join(['| '+' | '.join(f.columns)+' |','|'+'|'.join('---' for c in f)+'|',
             *['| '+' | '.join(cell(v) for v in row)+' |' for row in f.itertuples(index=False,name=None)]])


def main():
    summary=pd.read_csv(RESULTS/'summary.csv')
    content=['# 开发架次逐轴与选择结果',
      '下表先在各架次内计算 RMSE，再等权平均四架次和三个种子。角度用 rad，速度用 m/s，角速度用 rad/s，位置用 m。']
    for h in ('wave','200ms','500ms','1s'):
        f=summary.query('step==3200 and horizon==@h')[['model','loss','schedule',*AXES,*v7.VECTOR]]
        content.extend(['## 3,200 步 · '+h,table(f)])
    choices=pd.read_csv(RESULTS/'lofo.csv')
    held=pd.read_csv(RESULTS/'held.csv')
    rows=[]
    for (model,rule),g in choices.groupby(['model','rule']):
        g=g.sort_values('held_flight')
        h=held[(held.model==model)&(held.rule==rule)]
        rows.append(dict(候选=model,优化目标='速度' if rule=='speed_under_rate' else '角速度',
            各折步数='/'.join('无' if pd.isna(k) else str(int(k)) for k in g.chosen_step),
            可选折=g.chosen_step.notna().sum(),留出满足=g.held_constraint_met.eq(True).sum(),
            速度=h.v_vec.mean(),角速度=h.w_vec.mean(),位置=h.position_vec.mean()))
    content.extend(['## 留一开发架次', '各折按 log_23、24、28、29 排列。留出指标只对有可行候选的折计算，缺折时参看覆盖数。',table(pd.DataFrame(rows))])
    (RESULTS/'tables_zh.md').write_text('\n\n'.join(content)+'\n')


if __name__=='__main__': main()
