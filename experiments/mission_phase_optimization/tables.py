"""Human-readable metrics supplement. CSVs retain the unrounded measurements."""
import pandas as pd
from dynamics import AXES, MODELS, RESULT, VECTOR


def quant(value):
    return f'{value:.4f}'


def main():
    summary=pd.read_csv(RESULT/'summary.csv')
    keys=AXES+VECTOR
    names=['roll','pitch','前向速度','右向速度','vD','p','q','r','三维速度','三维角速度','位置']
    out=['# 开发验证集预测指标','','每格为架次及种子等权 RMSE。角度为 rad，速度为 m/s，角速度为 rad/s，位置为 m。','']
    for step in (1600,3200):
        for h,desc in [('wave','全时域'),('200ms','0.2 s'),('500ms','0.5 s'),('1s','1 s')]:
            out.extend([f'## {step} 步 · {desc}','','| 模型 | '+' | '.join(names)+' |','|---|'+'---:|'*len(names)])
            rows=summary.query('step==@step and horizon==@h').set_index('model')
            for model in MODELS:
                out.append('| '+model+' | '+' | '.join(quant(rows.loc[model,k]) for k in keys)+' |')
            out.append('')
    out.extend(['## 留一架次检查点选择','',
                '下列步数按留出 log_23、log_24、log_28、log_29 的顺序。筛选阈值只取其余三架。末三列是四个留出架次上实际取得的等权结果。','',
                '| 模型 | 规则 | 各折所选步数 | 选出 / 留出满足约束 | 速度 | 角速度 | 位置 |',
                '|---|---|---|---|---:|---:|---:|'])
    choices=pd.read_csv(RESULT/'lofo_choices.csv')
    held=pd.read_csv(RESULT/'lofo_held.csv')
    for (model,rule),g in choices.groupby(['model','rule']):
        g=g.sort_values('held_flight')
        steps='、'.join('无' if pd.isna(n) else str(int(n)) for n in g.chosen_step)
        n=int(g.chosen_step.notna().sum())
        met=int(g.held_constraint_met.eq(True).sum())
        vals=held[(held.model==model)&(held.rule==rule)][VECTOR].mean()
        values=' | '.join('—' if pd.isna(v) else quant(v) for v in vals)
        which='约束角速度，选速度' if rule=='speed_under_rate' else '约束速度，选角速度'
        out.append(f'| {model} | {which} | {steps} | {n}/4 · {met}/4 | {values} |')
    (RESULT/'tables_zh.md').write_text('\n'.join(out).rstrip()+'\n')


if __name__=='__main__':
    main()
