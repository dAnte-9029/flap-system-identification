"""Export paper tables and vector/raster figures using common flight-level support."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_v21 import OUT,V20,AXES,v16,support,get_pred
from stats_v21 import bootstrap
P=OUT/'paper'
T=OUT/'tables'
ENC=('GRU','TCN','MLP')
COLORS=['#234e70','#cc6942','#008577','#845779']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def export(tab,name):
    tab.to_csv(P/(name+'.csv'),index=False)
    tab.to_latex(P/(name+'.tex'),index=False,float_format='%.4f',escape=True)

def save(fig,name):
    fig.tight_layout()
    fig.savefig(P/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(P/(name+'.png'),dpi=220,bbox_inches='tight')
    plt.close(fig)

def tables(d,c):
    bands=['20-100','120-200','520-1000','all','200','500','1000']
    def select(arms,bands,metrics,name):
        subset=d[(d.split=='dev')&d.arm.isin(arms)&d.band.isin(bands)].copy()
        subset['band']=pd.Categorical(subset.band,categories=bands,ordered=True)
        export(subset.sort_values(['arm','band'])[['arm','band',*metrics]],name)
    select([e+'-'+m for e in ENC for m in ('ABC','C')],bands,['speed','rate','position'],'encoders')
    heads=['GRU-ABC']+['GRU-ABC-'+v for v in ('nodense','ctxinit','ctxonly','cap')]
    select(heads,['20-100','120-200'],AXES,'head_axes')
    select(heads,['20-100','120-200','220-500','520-1000','all'],['speed','rate','position'],'head_paths')
    select(heads,['200','220','240','260','280','300'],['closure_roll','closure_pitch'],'transition')
    select(heads,['20-100','120-200'],['inc_'+a for a in AXES],'increments')
    export(c[c.contrast.isin(['cap>Full','nodense>Full'])&c.band.isin(['20-100','120-200','all'])&c.metric.isin(['speed','rate','position'])],'matched_capacity')
    export(c[(c.split=='train')&c.band.isin(['20-100','520-1000','all','1000'])&c.metric.isin(['q','speed','rate','v_frame_x','v_frame_y','position'])],'held_date_pairs')
    cost=pd.read_csv(T/'cost.csv').groupby(['arm','encoder_params','parameters','trainable','device'])[['median_ms','p95_ms']].median().unstack().reset_index()
    cost.columns=[' '.join(col).strip() for col in cost.columns]
    export(cost,'compute')
    b=pd.read_parquet(T/'path_contributions.parquet')
    export(b.groupby(['arm','lead','axis','date','seed'])[['skip_rms','correction_rms','residual_cosine']].mean().groupby(['arm','lead','axis']).mean().reset_index(),'path_decomposition')

def interaction(c):
    fig,axes=plt.subplots(1,3,figsize=(10,3))
    rows=[]
    for ax,(band,metric,effects) in zip(axes,[('520-1000','v_frame_x',['C>AC','BC>ABC']),('520-1000','v_frame_y',['C>AC','BC>ABC']),('20-100','rate',['C>BC','AC>ABC'])]):
        for j,ef in enumerate(effects):
            for ix,e in enumerate(ENC):
                row=c[(c.split=='dev')&(c.contrast==e+':'+ef)&(c.band==band)&(c.metric==metric)].iloc[0]
                rows.append(row)
                ax.errorbar(ix+(j-.5)*.18,row.gain,yerr=[[row.gain-row.lo],[row.hi-row.gain]],fmt='o',color=COLORS[j],label=ef if ix==0 else None)
        ax.set(xticks=range(3),xticklabels=ENC,title=f'{metric} · {band} ms',ylabel='Paired RMSE reduction')
        ax.axhline(0,color='.65',lw=.8)
        ax.legend(frameon=False)
    save(fig,'encoder_interactions')
    export(pd.DataFrame(rows),'encoder_interactions')

def coverage(d):
    seq=[('A',['GRU-ABC-origin','GRU-ABC-a100','GRU-ABC-a300','GRU-ABC'],[0,100,300,500]),
         ('B',['GRU-ABC-nodense','GRU-ABC-b100','GRU-ABC-b200','GRU-ABC'],[0,100,200,500])]
    fig,axs=plt.subplots(2,2,figsize=(8,5.6))
    rows=[]
    for i,(route,names,spans) in enumerate(seq):
        for j,(metric,bands) in enumerate([('speed',['20-100','520-1000']),('rate',['20-100','520-1000'])]):
            ax=axs[i,j]
            for k,band in enumerate(bands):
                gd=d[(d.split=='dev')&(d.band==band)].set_index('arm')
                points=[(n,x,gd.at[n,metric]) for n,x in zip(names,spans) if n in gd.index]
                ax.plot([p[1] for p in points],[p[2] for p in points],'o-',color=COLORS[k],label=band+' ms')
                rows.extend((route,n,x,metric,band,y) for n,x,y in points)
            ax.set(xlabel=f'{route} history span (ms)',ylabel=metric+' RMSE',xticks=spans)
            ax.legend(frameon=False)
    save(fig,'history_span')
    export(pd.DataFrame(rows,columns='route arm span metric band rmse'.split()),'history_span')

def heat():
    g=pd.read_csv(T/'gradients.csv')
    fig,axs=plt.subplots(2,4,figsize=(12,5))
    for axis,ax in zip(AXES,axs.flat):
        z=g[g.axis==axis].pivot(index='lag',columns='lead',values='sensitivity')
        im=ax.pcolormesh(z.columns,z.index,np.log10(z.to_numpy()+1e-6),shading='nearest',vmin=-4,vmax=.5,cmap='viridis',rasterized=False)
        ax.set(title=axis,xlabel='Lead (ms)',ylabel='History lag (ms)')
    fig.subplots_adjust(right=.9,wspace=.45,hspace=.55)
    bar=fig.add_axes([.925,.16,.012,.68])
    fig.colorbar(im,cax=bar,label='log10 RMS normalized sensitivity')
    for ext in ('pdf','png'): fig.savefig(P/('history_sensitivity.'+ext),dpi=220,bbox_inches='tight')
    plt.close(fig)

def wave():
    _,r=support(None)
    origins=pd.read_csv(V20/'wave_origins.csv')
    row=origins.query("condition=='ordinary'").iloc[0]
    idx=r.index[(r.key==row.key)&(r.t_us==row.t_us)][0]
    offset=r.index.get_loc(idx)
    curves={'Observed':v16.array('dev_y')[idx,26:]}
    for a in ['GRU-ABC','GRU-ABC-nodense','GRU-ABC-cap']:curves[a]=get_pred(a,17,None,r)[offset]
    fig,axs=plt.subplots(2,4,figsize=(12,5))
    rows=[]
    for i,(axis,ax) in enumerate(zip(AXES,axs.flat)):
        for (arm,series),col in zip(curves.items(),['black']+COLORS):
            ts=np.arange(1,51)*20
            ax.plot(ts,series[:,i],label=arm,color=col,lw=1.1)
            rows.extend((row.key,idx,row.t_us,arm,axis,t,y) for t,y in zip(ts,series[:,i]))
        ax.set(title=axis,xlabel='Lead (ms)',ylabel=['rad','m/s','rad/s'][0 if i<2 else 1 if i<5 else 2])
    axs[0,0].legend(fontsize=6,frameon=False)
    save(fig,'flight_waveform')
    export(pd.DataFrame(rows,columns='key archive_row t_us arm axis lead value'.split()),'flight_waveform')

def held(d):
    daily=pd.read_csv(T/'by_date_seed.csv.gz')
    fig,axs=plt.subplots(1,3,figsize=(11,3.7))
    rows=[]
    for ax,(a,b,band,metric) in zip(axs,[('GRU-BC','GRU-ABC','520-1000','v_frame_x'),('GRU-ABC-nodense','GRU-ABC','20-100','rate'),('GRU-AB','GRU-ABC','20-100','q')]):
        z=daily[(daily.split=='train')&(daily.band==band)].pivot(index=['date','seed'],columns='arm',values=metric)
        gain=(z[a]-z[b]).unstack()
        for j,seed in enumerate(gain.columns):
            ax.scatter(range(len(gain)),gain[seed],color=COLORS[j],s=12,label=str(seed))
        rows.extend((day,s,a,b,band,metric,gain.at[day,s]) for day in gain.index for s in gain.columns)
        ax.axhline(0,lw=.8,color='.6')
        ax.set(title=f'{a} vs Full · {metric}',ylabel='Paired RMSE reduction',xlabel='Held date',xticks=range(len(gain)),xticklabels=[x[5:] for x in gain.index])
        ax.tick_params(axis='x',rotation=75)
    axs[0].legend(frameon=False,fontsize=7)
    save(fig,'held_date_effects')
    export(pd.DataFrame(rows,columns='date seed reference candidate band metric gain'.split()),'held_date_effects')

def harmonic_table():
    h=pd.read_csv(T/'held_harmonics.csv.gz')
    rows=[]
    for (k,axis),g in h.groupby(['harmonic','axis']):
        z=g.pivot(index=['date','flight','seed'],columns='arm',values='recovered')
        d=z['GRU-ABC']-z['GRU-AB']
        fl=d.groupby(['date','flight']).mean()
        days=fl.groupby('date').mean()
        sd=d.groupby(['seed','date']).mean().groupby('seed').mean()
        lo,hi=np.percentile(bootstrap(fl.index)@fl,[2.5,97.5])
        rows.append((k,axis,days.mean(),lo,hi,(days>0).sum(),(fl>0).sum(),*sd))
    export(pd.DataFrame(rows,columns='harmonic axis gain lo hi dates_positive flights_positive seed17 seed23 seed42'.split()),'harmonic_pairs')

if __name__=='__main__':
    P.mkdir(exist_ok=True)
    d=pd.read_csv(T/'means.csv'); c=pd.read_csv(T/'contrasts.csv.gz')
    tables(d,c); interaction(c); coverage(d); heat(); wave(); held(d); harmonic_table()
