"""Flight-balanced endpoint scores, date replication and decision figures."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mission_windows import AX,OUT
MET=AX+['position','heading','finite','exit']

def main():
    flight=pd.read_csv(OUT/'flight.csv.gz')
    f=flight[flight['mode'].isin(['factual','native'])]
    keys=['arm','block_ms','mode','ms']
    by=f.groupby(keys+['date','flight'])[MET].mean().reset_index()
    overall=by.groupby(keys)[MET].mean()
    ns=f.groupby(keys+['date','flight']).n.first().groupby(keys).agg(['sum','size'])
    overall=overall.join(ns.rename(columns={'sum':'origins','size':'flights'}))
    overall.to_csv(OUT/'summary.csv')
    bydate=by.groupby(keys+['date'])[MET].mean()
    bydate.to_csv(OUT/'date_summary.csv')
    global_scores=overall.reset_index()
    all_dates=bydate.reset_index()
    gate=[]
    for q in [100,200,500]:
        for ms in [1000,2000,4000]:
            s=global_scores.query("arm=='Full' and block_ms==@q and ms==@ms").iloc[0]
            h=global_scores.query("arm=='hold' and ms==@ms").iloc[0]
            a=all_dates.query("arm=='Full' and block_ms==@q and ms==@ms").set_index('date')
            b=all_dates.query("arm=='hold' and ms==@ms").set_index('date')
            rep=((a[['vx','position']]/b[['vx','position']])<=.9).all(1).sum()
            worst=(s[AX]/h[AX]).max()
            passed=s.vx<=.9*h.vx and s.position<=.9*h.position and worst<=1.1 and s.finite==1 and rep>len(a)/2
            gate.append([q,ms,s.vx/h.vx,s.position/h.position,worst,rep,len(a),passed])
    pd.DataFrame(gate,columns=['block_ms','ms','vx_ratio','position_ratio','worst_axis_ratio','dates_pass','dates','pass']).to_csv(OUT/'gate.csv',index=False)
    fig,axs=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
    for q,label in [(0,'Hold motion'),(20,'20 ms'),(100,'100 ms'),(200,'200 ms'),(500,'500 ms')]:
        seg=global_scores.query("arm in ['Full','hold'] and block_ms==@q and ms>=1000")
        for ax,col in zip(axs,['vx','position','exit']):
            v=seg[col].to_numpy()
            if col!='exit' and q==20:
                # The 20 ms divergence is given in the table; keep useful curves legible.
                v=np.where(seg.ms<=2000,v,np.nan)
            ax.plot(seg.ms/1000,v,'.-',label=label)
    for ax,label in zip(axs,['Forward velocity RMSE (m/s)','Displacement RMSE (m)','Ever outside joint support (fraction)']):
        ax.set(xlabel='Propagation time (s)',ylabel=label,xticks=[1,2,4,8]);ax.grid(alpha=.2)
    axs[0].legend(fontsize=8)
    fig.savefig(OUT/'propagation.png',dpi=155);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for c in ['vx','position']:
        sel=all_dates.query("arm in ['Full','hold'] and block_ms in [0,500] and ms==4000")
        p=sel.pivot(index='date',columns='block_ms',values=c)
        axs[0].plot(p.index.str[-5:],p[500]/p[0],'.-',label=c)
    axs[0].axhline(.9,ls=':',color='k');axs[0].set(ylabel='4 s RMSE ratio (500 ms / hold)',xlabel='Development date');axs[0].legend()
    changes=pd.read_csv(OUT/'changes.csv').groupby(['channel','sign']).isolated.sum().unstack()
    changes.rename(columns={-1:'Decrease',1:'Increase'}).plot.bar(ax=axs[1],rot=0,color=['#416788','#df8b34'])
    axs[1].set(xlabel='Reference',ylabel='Isolated-change windows');axs[1].legend(title='')
    fig.savefig(OUT/'coverage.png',dpi=155);plt.close(fig)
if __name__=='__main__':main()
