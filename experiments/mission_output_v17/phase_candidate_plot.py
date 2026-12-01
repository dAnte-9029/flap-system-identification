"""Show the same task-calibrated clock under both evaluation contracts."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent


def main():
    days=pd.read_csv(HERE/'results/h1s_dates.csv.gz')
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for row,mode in enumerate(['oof','dev']):
        for col,(horizon,metric) in enumerate([('520–1000','p'),('1000','w_vec')]):
            data=days[(days.name==mode)&(days.horizon==horizon)]
            scores=data.groupby(['variant','date'])[metric].mean().unstack('variant')
            diff=(scores.S2-scores.S0)*1000
            ax=axes[row,col]
            ax.bar(np.arange(len(diff)),diff,color=np.where(diff<0,'#087f70','#a34c35'))
            ax.axhline(0,color='black',lw=.7)
            ax.set_xticks(np.arange(len(diff)),[s[5:] for s in diff.index],rotation=50,ha='right')
            ax.set(title=('Fixed-fold held dates' if mode=='oof' else 'Full V2, development dates')+
                   (' · late p' if col==0 else ' · endpoint angular rate'),ylabel='S2 minus S0 RMSE (mrad/s)')
    fig.savefig(HERE/'figures/s2_by_date.png',dpi=150)


if __name__=='__main__':
    main()
