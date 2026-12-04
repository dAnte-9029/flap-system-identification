from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from actions import OUT

def combine(prefix):
    return pd.concat([pd.read_csv(f) for f in sorted(OUT.glob(prefix))],ignore_index=True)

def main():
    eps=combine('episodes_*.csv.gz')
    # Column suffix 2 in the evaluator denotes squared per-block accumulation;
    # stored episode metrics already have the square root and physical units.
    eps=eps.rename(columns={'cross2':'cross','path2':'path','height2':'height','head2':'heading','smooth2':'smooth'})
    key=['arm','seed','kind','stage']
    metrics=['path','cross','height','heading','progress','endpoint','smooth','failed','completed','truncated','state_exit','seq_exit','state_exit_blocks','seq_exit_blocks','clean_seconds','seconds','return']
    fl=eps.groupby(key+['date','flight'])[metrics].mean().reset_index()
    score=fl.groupby(key)[metrics].mean().reset_index()
    dates=fl.groupby(key+['date'])[metrics].mean().reset_index()
    decisions=[]
    for (arm,seed),g in score.groupby(['arm','seed']):
        fixed=g.query("stage=='fixed'").iloc[0]
        date=dates.query('arm==@arm and seed==@seed')
        f=date.query("stage=='fixed'").set_index('date')
        for _,r in g.query("stage=='trained'").iterrows():
            k=r.kind
            rep=(date.query("kind==@k and stage=='trained'").set_index('date').path<f.path).sum()
            ratios=(r.path/fixed.path,r.progress/fixed.progress,r.failed-fixed.failed,r.state_exit-fixed.state_exit,r.seq_exit-fixed.seq_exit)
            gain,movement,fail,state,seq=ratios
            decisions.append([arm,seed,k,*ratios,rep,bool(gain<=.90 and movement>=.90 and max(fail,state,seq)<=.05 and rep>len(f)/2)])
    score.to_csv(OUT/'control_summary.csv',index=False)
    dates.to_csv(OUT/'date_control.csv',index=False)
    pd.DataFrame(decisions,columns=['arm','seed','kind','path_ratio','progress_ratio','delta_failed','delta_state_exit','delta_seq_exit','dates_better','supported']).to_csv(OUT/'decisions.csv',index=False)
    pair=combine('paired_*.csv.gz')
    paired=pair.groupby(key).agg(origins=('origin','size'),shared_origins=('path','count'),shared_seconds=('common_seconds','mean'),
                               path=('path','mean'),fixed_path=('fixed_path','mean'))
    paired.to_csv(OUT/'supported_prefix.csv')
    rc=pd.read_csv(OUT/'reconstruction.csv').groupby(['block','kind']).mean(numeric_only=True)
    for c in rc:
        if c.endswith(('mse','rate2')):rc[c]=np.sqrt(rc[c])
    rc.to_csv(OUT/'actions_summary.csv')
    colors={'A':'#ad6229','B':'#42658b','C':'#338473'}
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    for k,c in colors.items():
        curve=pd.read_csv(OUT/f'curve_{k}.csv')
        axes[0].plot(curve.rollout,curve.reward_per_s,color=c,label=k)
        axes[1].plot(curve.rollout,curve.failures/curve.episodes.clip(lower=1),color=c,label=k)
    for a,y in zip(axes,['Reward per simulated second','Failed / ended training episodes']):
        a.set(xlabel='On-policy rollout (before update)',ylabel=y);a.legend();a.grid(alpha=.2)
    fig.savefig(OUT/'learning.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    score['policy']=np.where(score.stage=='fixed','fixed',score.kind)
    score['dynamics']=score.arm+'-'+score.seed.astype(str)
    for ax,col,label in zip(axes,['path','seq_exit'],['Path RMSE (m)','Ever outside sequence support']):
        s=score.query("stage!='initial'").pivot(index='dynamics',columns='policy',values=col)
        s[['fixed','A','B','C']].plot.bar(ax=ax,color=['#666666',*colors.values()],rot=20)
        ax.set(xlabel='',ylabel=label);ax.legend(fontsize=7)
    fig.savefig(OUT/'transfer.png',dpi=150);plt.close(fig)
    tr=pd.read_csv(OUT/'trace_Full17.csv')
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for (k,stage),g in tr[tr.stage!='initial'].groupby(['kind','stage']):
        label='fixed' if stage=='fixed' else k
        axes[0].plot(np.r_[0,g.x],np.r_[0,g.y],label=label);axes[1].plot(np.r_[0,g.time],-np.r_[0,g.z],label=label)
    row=tr.iloc[0];s=4*row.target_speed
    axes[0].plot([0,s*np.cos(row.target_yaw)],[0,s*np.sin(row.target_yaw)],'k:',label='target segment')
    axes[1].axhline(-row.target_down,ls=':',color='k',label='target')
    axes[0].set(xlabel='Forward displacement (m)',ylabel='Right displacement (m)')
    axes[1].set(xlabel='Time (s)',ylabel='Height change (m)')
    for ax in axes:ax.legend(fontsize=8)
    fig.savefig(OUT/'trajectory.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
