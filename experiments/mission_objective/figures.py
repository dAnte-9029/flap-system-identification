from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from engine import RESULTS,MAIN


def save(fig,name):
    fig.tight_layout()
    fig.savefig(RESULTS/f'{name}.png',dpi=150,bbox_inches='tight')
    plt.close(fig)


def main():
    frame=pd.read_csv(RESULTS/'summary.csv').query("horizon=='wave'")
    fig,ax=plt.subplots(2,3,figsize=(11,6),sharex=True)
    for j,m in enumerate(MAIN):
        for s in ('S0','S1','S2'):
            f=frame.query("model==@m and loss=='L0' and schedule==@s and step>=1600").sort_values('step')
            for i,y in enumerate(('v_vec','w_vec')):
                ax[i,j].plot(f.step,f[y],'o-',label=s,ms=3)
                ax[i,j].grid(alpha=.2)
        ax[0,j].set_title(m)
        ax[1,j].set_xlabel('optimizer updates')
    ax[0,0].set_ylabel('velocity RMSE (m/s)'); ax[1,0].set_ylabel('angular RMSE (rad/s)')
    ax[0,0].legend()
    save(fig,'schedule')
    front=pd.read_csv(RESULTS/'pareto.csv').query('nondominated')
    fig,ax=plt.subplots(1,3,figsize=(14,4.6),sharex=True,sharey=True)
    for a,(loss,sch) in zip(ax,[('L0','S0'),('L2','S0'),('L2','S2')]):
        for m,g in frame.query('loss==@loss and schedule==@sch').groupby('model'):
            a.scatter(g.v_vec,g.w_vec,s=10,alpha=.3)
            row=g.query('step==3200').iloc[0]
            a.plot(row.v_vec,row.w_vec,'o',ms=5,label=m)
        if (loss,sch)==('L2','S2'):
            e=frame.query("loss=='L2event' and schedule=='S2' and step==3200").iloc[0]
            a.scatter(e.v_vec,e.w_vec,marker='D',c='black',s=25,label='AngTanh event')
        local=front[(front.loss==loss)&(front.schedule==sch)].sort_values('v_vec')
        if len(local):
            a.plot(local.v_vec,local.w_vec,'k:*',markersize=8)
            a.annotate('global frontier',xy=(local.v_vec.iloc[0],local.w_vec.iloc[0]),
                       xytext=(15,18),textcoords='offset points',fontsize=8,
                       arrowprops={'arrowstyle':'->','lw':.6})
        a.set_xlabel('velocity RMSE (m/s)'); a.set_title(loss+' / '+sch)
        a.grid(alpha=.2)
    ax[0].set_ylabel('angular RMSE (rad/s)')
    ax[-1].legend(fontsize=7,bbox_to_anchor=(1.02,1),loc='upper left')
    save(fig,'pareto')
    fig,ax=plt.subplots(1,3,figsize=(11,3.8),sharex=True)
    f=pd.read_csv(RESULTS/'spectrum.csv').query("split=='validation'")
    for method,g in f.groupby('method'):
        d=g.groupby('hz')[['p','q','r']].mean()
        for k,col in enumerate('pqr'):
            ax[k].semilogy(d.index,d[col],label=method)
    for k,col in enumerate('pqr'):
        ax[k].set_title(col);ax[k].set_xlabel('frequency (Hz)');ax[k].axvline(25,ls=':',c='black')
        ax[k].grid(alpha=.2)
    ax[0].set_ylabel('PSD ((rad/s)²/Hz)'); ax[2].legend(fontsize=7)
    save(fig,'native_spectra')
    f=pd.read_csv(RESULTS/'event_metrics.csv').query("target=='spike' and unit=='event' and flight=='pooled'")
    fig,ax=plt.subplots(1,2,figsize=(9,3.8))
    for name,g in f.groupby('features'):
        q=g.groupby('first_step')[['ap','recall']].mean()
        for i,m in enumerate(('ap','recall')):
            ax[i].plot([.1,.35,.75],q[m],'o-',label=name)
    for a,m in zip(ax,['event AP','event recall at training threshold']):
        a.set_xlabel('lead bin midpoint (s)');a.set_ylabel(m);a.grid(alpha=.2)
    ax[1].legend(fontsize=7)
    save(fig,'event_prediction')


if __name__=='__main__': main()
