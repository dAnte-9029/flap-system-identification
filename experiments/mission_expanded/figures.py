"""Figures use fixed checkpoints, matched dates and three-seed means."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import *

def main():
    figdir=HERE/'figures';figdir.mkdir(exist_ok=True)
    ds=pd.read_csv(OUT/'metrics_summary.csv.gz').query("scope=='new_mission' and horizon=='wave' and weighting=='date_equal'")
    models=['M5','AngTanh','M6','Transformer','Transformerphase','GRU','TCN']
    colors=plt.get_cmap('tab10').colors
    before=ds[ds.arm=='D0'].set_index('model')
    after=ds[(ds.arm=='D2')&(ds.schedule=='S0')&(ds.step==4800)].set_index('model')
    fig,ax=plt.subplots(figsize=(7,4.4),layout='constrained')
    for m,c in zip(models,colors):
        a=before.loc[m];b=after.loc[m]
        ax.annotate('',xy=(b.v_vec,b.w_vec),xytext=(a.v_vec,a.w_vec),arrowprops=dict(arrowstyle='->',color=c,lw=1.4))
        ax.scatter(a.v_vec,a.w_vec,marker='o',facecolor='white',edgecolor=c)
        ax.scatter(b.v_vec,b.w_vec,c=[c],label=m)
    ax.set(xlabel='3D velocity RMSE (m/s)',ylabel='3D angular-rate RMSE (rad/s)',title='Frozen v8 (open) to expanded Mission training (filled)')
    ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2);fig.savefig(figdir/'coverage_pareto.png',dpi=170);plt.close(fig)
    p=pd.read_csv(OUT/'metrics_paired_date_seed.csv.gz')
    g=p[(p.scope=='new_mission')&(p.horizon=='wave')&p.comparison.isin(['M5_phase','Transformer_phase'])&p.candidate.str.endswith('|4800')]
    fig,axes=plt.subplots(1,2,figsize=(8,3.3),layout='constrained')
    for ax,col,units in zip(axes,['vD','q'],['m/s','rad/s']):
        z=g.groupby(['date','comparison'])[col].mean().unstack()
        z.index=z.index.str[-2:]
        z.rename(columns={'M5_phase':'M5','Transformer_phase':'Transformer'}).plot.bar(ax=ax,color=['#475985','#00857b'])
        ax.axhline(0,c='black',lw=.6);ax.set(xlabel='September day',ylabel=f'RMSE reduction ({units})',title=col)
    fig.savefig(figdir/'phase_by_date.png',dpi=170);plt.close(fig)
    tr=pd.read_csv(OUT/'training_curves.csv.gz')
    fig,axes=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
    for m,c in zip(models,colors):
        g=tr[tr.tag.str.startswith('D2_'+m+'_S0_')].groupby('step')
        for ax,metric in zip(axes,['physical','dev_physical']):
            v=g[metric].mean()
            ax.plot(v.index,v,c=c,label=m);ax.set_xlabel('Optimizer updates');ax.axvline(3200,lw=.3,c='grey')
    axes[0].set_ylabel('Weighted normalized training MSE');axes[1].set_ylabel('Fixed Mission preview MSE')
    axes[1].legend(fontsize=7,ncol=2)
    fig.savefig(figdir/'convergence.png',dpi=170);plt.close(fig)
if __name__=='__main__':main()
