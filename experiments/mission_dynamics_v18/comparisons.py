"""Within-seed/flight paired factorial effects and lead-specific development metrics."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
AXES=['roll','pitch','v_frame_x','v_frame_y','vD','p','q','r']
PAIRS=[('propagation','direct'),('rate_propagation','rate_direct'),
       ('rate_propagation','propagation'),('rate_direct','direct'),
       ('direct','V2'),('propagation','V2'),('rate_direct','V2'),('rate_propagation','V2')]


def summarize():
    cols=AXES+['speed','rate','position']
    df=pd.read_parquet(OUT/'flight.parquet').set_index(['arm','range','seed','date','flight'])[cols]
    rows=[]
    for arm,base in PAIRS:
        candidate=df.loc[arm]
        reference=df.loc[base]
        delta=candidate-reference
        for group, values in delta.groupby('range'):
            flight=values.groupby(['date','flight']).mean()
            date_seed=values.groupby(['date','seed']).mean()
            date=date_seed.groupby('date').mean()
            seed=date_seed.groupby('seed').mean()
            baseline=reference.loc[group].groupby(['seed','date']).mean().mean()
            gain= -100*date.mean()/baseline
            for metric in cols:
                rows.append((arm,base,group,metric,date.mean()[metric],gain[metric],
                             (date[metric]<0).sum(),(seed[metric]<0).sum(),(flight[metric]<0).sum()))
    pd.DataFrame(rows,columns=['candidate','reference','range','metric','difference','rmse_gain_pct',
                                'days_won','seeds_won','flights_won']).to_csv(OUT/'pair_summary.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True)
    summ=pd.read_csv(OUT/'summary.csv')
    for arm in ['V2','propagation','rate_direct','rate_propagation']:
        sub=summ[summ.arm.eq(arm)&summ.range.str.isdigit()].copy()
        sub['ms']=sub.range.astype(int)
        sub=sub.sort_values('ms')
        for ax,metric,unit in zip(axes.flat,['speed','rate','v_frame_y','position'],['m/s','rad/s','m/s','m']):
            ax.plot(sub.ms,sub[metric],label=arm)
            ax.set_ylabel(f'{metric} RMSE ({unit})')
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel('lead (ms)')
    fig.tight_layout()
    fig.savefig(HERE/'figures'/'rmse_by_lead.png',dpi=160)


if __name__=='__main__':
    summarize()
