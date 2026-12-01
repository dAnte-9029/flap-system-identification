from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    summary=pd.read_csv(HERE/'summary.csv')
    fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True)
    for feature,ax in zip(('initial','token_20','token_220','token_520'),axes.flat):
        for arm,group in summary.query('feature==@feature').groupby('arm'):
            ax.plot(group.lead_ms,group.norm8,label=arm.removeprefix('rate_'))
        ax.set_title('Initial latent state' if feature=='initial' else 'TCN input at '+feature.split('_')[1]+' ms')
        ax.set_ylabel('Output shift (D2 units)')
        ax.grid(alpha=.2)
    axes[0,0].legend()
    for ax in axes[1]:
        ax.set_xlabel('Absolute forecast lead (ms)')
    fig.tight_layout()
    fig.savefig(HERE/'sensitivity.png',dpi=160)
    keys=['seed','arm','feature','lead_ms']
    d=pd.read_parquet(HERE/'date.parquet').reset_index().groupby(keys).mean(numeric_only=True).reset_index()
    keep=[]
    for (seed,arm,feature),group in d.groupby(['seed','arm','feature']):
        step=20 if feature=='initial' else int(feature.split('_')[1])
        group=group[group.lead_ms>=step].reset_index(drop=True)
        first=group.loc[0,'norm8']
        for band,part in [('first',group.iloc[:1]),('first5',group.iloc[:5]),('next5',group.iloc[5:10]),
                          ('after10',group.iloc[10:]),('last',group.iloc[-1:])]:
            keep.append(dict(seed=seed,arm=arm,feature=feature,band=band,mean_norm8=part.norm8.mean(),
                             mean_frac_first=part.norm8.mean()/first,
                             mean_velocity=part.v_vec.mean(),mean_angular=part.w_vec.mean()))
    pd.DataFrame(keep).to_csv(HERE/'persistence.csv',index=False)


if __name__=='__main__':
    main()
