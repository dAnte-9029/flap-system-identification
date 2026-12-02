from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
DEST=OUT/'paper'
DEST.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
axes=['roll','pitch','v_frame_x','v_frame_y','vD','p','q','r']
labels=['Roll (rad)','Pitch (rad)','Forward (m/s)','Right (m/s)','Down (m/s)','p (rad/s)','q (rad/s)','r (rad/s)']
def save(fig,name):
    fig.tight_layout()
    for ext in ['pdf','png']:
        fig.savefig(DEST/f'{name}.{ext}',bbox_inches='tight',dpi=180)
    plt.close(fig)
def tab(df,name):
    df.to_csv(DEST/f'{name}.csv')
    (DEST/f'{name}.tex').write_text(df.to_latex(float_format='%.4f',escape=True))
def main():
    d=pd.read_csv(OUT/'summary.csv',dtype={'band':str})
    dev=d.query("split=='dev'")
    metrics=['speed','rate','position']
    def perf(arms,bands):
        return dev[dev.band.isin(bands)].pivot(index='arm',columns='band',values=metrics).loc[arms]
    tab(pd.DataFrame([[12,73,32086],[5,34,15727]],index=['Train / pooled OOF','Development'],columns=['Dates','Flights','Windows']),'I_dataset')
    major=['hold','linear','MLP','GRUcontext','LSTM','Base','C','Transformer','TransformerD2','M5','wide','Full']
    tab(perf(major,['20-100','all','1000']),'II_baselines')
    tab(perf(['Base','A','B','C','AB','AC','BC','Full'],['20-100','all','1000']),'III_factorial')
    tab(perf(['Full','BC','AC','AB'],['20-100','all']),'III_removal')
    tab(perf(['V2','dense','mlp','Full','prop','wide'],['20-100','120-200','all']),'IV_capacity')
    sd=pd.read_csv(OUT/'seed_sd.csv',dtype={'band':str})
    oof=d.query("split=='train' and band in ['20-100','all','1000']").merge(sd,on=['split','arm','band'],suffixes=('','_sd'))
    tab(oof.set_index(['arm','band'])[['speed','speed_sd','rate','rate_sd','position','position_sd']],'V_held_dates')
    cost=pd.read_csv(OUT/'benchmark.csv')
    tab(cost.groupby(['arm','device'])[['parameters','parameter_bytes','checkpoint_bytes','train_s','median_ms','p95_ms']].mean(),'VI_efficiency')
    leads=dev[dev.band.isin([str(k) for k in range(20,1001,20)])].copy()
    leads['ms']=leads.band.astype(int)
    fig,pan=plt.subplots(1,3,figsize=(10,3))
    for ax,m,unit in zip(pan,metrics,['Velocity (m/s)','Body rates (rad/s)','Position (m)']):
        for arm in ['GRUcontext','TransformerD2','C','Base','Full']:
            z=leads[leads.arm==arm].sort_values('ms')
            ax.plot(z.ms,z[m],label=arm)
        ax.set(xlabel='Lead (ms)',ylabel=unit)
    pan[-1].legend(fontsize=7)
    save(fig,'lead_errors')
    waves=pd.read_csv(OUT/'waveforms.csv')
    for case,f in waves.groupby('case'):
        fig,pan=plt.subplots(2,4,figsize=(11,4.5))
        for ax,m,l in zip(pan.flat,axes,labels):
            for arm in ['V2','dense','Full','measured']:
                z=f[f.arm==arm]
                ax.plot(z.ms,z[m],label=arm,linewidth=1.3,color='black' if arm=='measured' else None)
            ax.set(xlabel='Lead (ms)',ylabel=l)
        pan[0,-1].legend(fontsize=7)
        save(fig,'wave_'+case)
    e=pd.read_csv(OUT/'transition.csv',dtype={'band':str})
    e=e[e.band.isin([str(k) for k in range(180,341,20)])].copy()
    e['ms']=e.band.astype(int)
    fig,pan=plt.subplots(1,2,figsize=(7,3))
    for ax,m in zip(pan,['closure_roll','closure_pitch']):
        for (split,arm),z in e.groupby(['split','arm']):
            z=z.sort_values('ms')
            ax.plot(z.ms,z[m],marker='.',label=split+' '+arm)
        ax.set(xlabel='Lead (ms)',ylabel=m.replace('_',' ')+' (rad)')
    pan[-1].legend(fontsize=7)
    save(fig,'transition')
    fig,pan=plt.subplots(1,3,figsize=(11,3))
    for ax,arm in zip(pan,['BC','AC','AB']):
        a=dev[dev.arm==arm].set_index('band')
        b=dev[dev.arm=='Full'].set_index('band')
        gain=((a[axes]-b[axes])/a[axes]*100).loc[['20-100','120-200','220-500','520-1000']]
        im=ax.imshow(gain,aspect='auto',vmin=-30,vmax=30,cmap='RdBu')
        ax.set(xticks=range(8),xticklabels=['roll','pitch','vx','vy','vD','p','q','r'],yticks=range(4),yticklabels=gain.index,title='Full vs '+arm)
        ax.tick_params(axis='x',rotation=45)
    fig.colorbar(im,ax=pan[-1],label='RMSE reduction (%)')
    save(fig,'module_gains')
    cond=pd.read_parquet(OUT/'conditions.parquet')
    c=cond.groupby(['arm','feature','level','band','seed','date'])[['speed','rate']].mean().groupby(['arm','feature','level','band']).mean()
    p=c.xs('Base')-c.xs('Full')
    counts=cond.query("seed==17 and arm=='Full'").groupby(['feature','level','band']).windows.sum()
    table=c.xs('Base').add_suffix('_base').join(c.xs('Full').add_suffix('_full')).join(p.add_suffix('_gain')).join(counts)
    tab(table,'condition_scores')
    z=p.xs('near',level='band')
    fig,pan=plt.subplots(1,2,figsize=(8,3))
    for ax,m in zip(pan,['speed','rate']):
        z[m].unstack().plot.bar(ax=ax,legend=m=='rate')
        ax.set(ylabel='Paired '+m+' RMSE reduction',xlabel='')
        ax.tick_params(axis='x',rotation=35)
    save(fig,'condition_gains')
if __name__=='__main__':main()
