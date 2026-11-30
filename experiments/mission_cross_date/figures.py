"""Publication-size static figures from the frozen, common-support tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from catalog import SETTINGS
from support import *

OUT=RESULT.parent/'figures'
DOMS=['G0','G2','G3_2026-09','G3_2026-04']
NAMES={'G0':'Development · G0','G2':'Same config, stabilized · G2','G3_2026-09':'September transfer · G3',
       'G3_2026-04':'April logged phase · G3','same_date_new_flight':'Other loiter, same dates','same_flight_transfer':'Other segments, familiar flights'}
COLORS=dict(zip(SETTINGS,['#007a78','#e09b38','#ae4290','#4f65ab','#7d5128','#596771','#80a040']))
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2})


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=170,bbox_inches='tight')
    plt.close(fig)


def figures():
    OUT.mkdir(exist_ok=True)
    s=pd.read_csv(RESULT/'summary.csv').query("weighting=='date_equal' and horizon=='wave'")
    fig,axs=plt.subplots(2,2,figsize=(8,6),layout='constrained')
    for ax,dom in zip(axs.flat,DOMS):
        subset=s[(s.domain==dom)&s.model.isin(SETTINGS)].set_index('model').loc[list(SETTINGS)]
        pairs=subset[['v_vec','w_vec']].to_numpy()
        keep=[not (((pairs<=p).all(1))&((pairs<p).any(1))).any() for p in pairs]
        front=subset.loc[keep].sort_values('v_vec')
        ax.plot(front.v_vec,front.w_vec,c='#868686',lw=1,ls='--',zorder=1)
        for name,row in subset.iterrows():
            ax.scatter(row.v_vec,row.w_vec,c=COLORS[name],s=40)
        ax.set(title=NAMES[dom],xlabel='3D velocity RMSE (m/s)',ylabel='3D angular rate RMSE (rad/s)')
    handles=[Line2D([],[],marker='o',ls='',color=c,label=n) for n,c in COLORS.items()]
    fig.legend(handles=handles,loc='outside lower center',ncol=4,frameon=False)
    save(fig,'pareto')
    wave=pd.read_csv(RESULT/'waveforms.csv.gz')
    for metric in [('vD','q'),('p','predicted_hz')]:
        fig,axs=plt.subplots(3,2,figsize=(10,7),sharex=True,layout='constrained')
        for ax,(dom,g) in zip(axs.flat,wave.groupby('domain')):
            ax2=ax.twinx()
            for n,axis,color in zip(metric,[ax,ax2],['#146775','#993d48']):
                g0=g[g.model=='Transformerphase'].sort_values('step')
                t=g0.step*.02
                field='measured_hz' if n=='predicted_hz' else 'observed_'+n
                axis.plot(t,g0[field],color=color,lw=1.5,alpha=.48)
                axis.plot(t,g0[n],color=color,lw=1.3,ls='--')
                if n!='predicted_hz':
                    g1=g[g.model=='Transformer'].sort_values('step')
                    axis.plot(t,g1[n],color=color,lw=1,ls=':')
                axis.set_ylabel({'vD':'Down velocity (m/s)','q':'Pitch rate (rad/s)','p':'Roll rate (rad/s)','predicted_hz':'Flapping frequency (Hz)'}[n],color=color)
            ax.set_title(NAMES[dom])
            ax.set_xlabel('Prediction horizon (s)')
        fig.legend(handles=[Line2D([],[],color='.4',ls=ls,label=n) for ls,n in [('-','Observed'),('--','Phase Transformer / thrust clock'),(':','Plain Transformer')]],
                   loc='outside lower center',ncol=3,frameon=False)
        save(fig,'wave_'+'_'.join(metric))
    gains=pd.read_csv(RESULT/'phase_band_gain_date.csv')
    fig,axs=plt.subplots(1,3,figsize=(10,3.25),layout='constrained')
    for ax,c,unit in zip(axs,['vD','p','q'],['(m/s)²','(rad/s)²','(rad/s)²']):
        for j,dom in enumerate(DOMS):
            g=gains[gains.domain==dom].groupby('band')[c].mean().reindex(BANDS)
            ax.bar(np.arange(4)+(j-1.5)*.18,g,width=.18,label=NAMES[dom])
        ax.axhline(0,c='black',lw=.6)
        ax.set(title=c,xlabel='Frequency band (Hz)',ylabel='Plain − phase MSE '+unit,xticks=np.arange(4),xticklabels=['<2','2–6','6–11','≥11'])
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
    save(fig,'band_gain')
    dif=pd.read_csv(RESULT/'phase_gain_date.csv.gz').query("horizon=='wave'").groupby(['domain','date'])[['vD','q']].mean().reset_index()
    fig,axs=plt.subplots(2,2,figsize=(10,5),layout='constrained')
    for j,dom in enumerate(['G3_2026-09','G3_2026-04']):
        g=dif[dif.domain==dom];t=np.arange(len(g))
        for i,c in enumerate(['vD','q']):
            ax=axs[i,j]
            ax.bar(t,g[c],color=np.where(g[c]>=0,'#007a78','#b05250'))
            ax.axhline(0,c='black',lw=.7)
            ax.set(title=NAMES[dom],ylabel=c+' RMSE gain '+('m/s' if i==0 else 'rad/s'),xlabel='Flight day',xticks=t,xticklabels=g.date.str[-2:])
    save(fig,'phase_gain_by_date')
    fc=pd.read_csv(RESULT/'clock_date.csv.gz')
    fig,axs=plt.subplots(1,2,figsize=(8,3),layout='constrained')
    for ax,dom in zip(axs,['G3_2026-09','G3_2026-04']):
        for c,ls in [('thrust_clock','-'),('frequency_hold','--')]:
            a=fc[(fc.domain==dom)&(fc.clock==c)].groupby('step').phase2_deg.mean()
            ax.plot(a.index*.02,a,ls,label=c.replace('_',' '))
        ax.set(xlabel='Prediction horizon (s)',ylabel='Second-harmonic angle MAE (°)',title=NAMES[dom])
        ax.legend(frameon=False)
    save(fig,'clock_transfer')


if __name__=='__main__': figures()
