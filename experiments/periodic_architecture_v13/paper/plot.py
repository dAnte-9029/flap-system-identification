"""Run standalone with --redraw to use only the figure CSVs."""
import os,sys
from pathlib import Path
P=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(P.parent/'cache/mpl')
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FuncFormatter
plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False})
colors=dict(mlp='#74777C',gru='#0072B2',lstm='#DC654E',tcn='#008765',transformer='#AC4684')
for i,ref,models,labels,title in [
    (16,'Full',['tcn','transformer'],['PoolH','PoolR','PoolBoth'],'Pooling historical and rollout records'),
    (17,'RU',['gru','lstm'],['Current','Mean','Separate'],'Adding a readout branch to recurrent predictors')]:
    if i==17 and '--e16' in sys.argv:continue
    if i==16 and '--e17' in sys.argv:continue
    path=P/f'e{i}.csv'
    if '--redraw' not in sys.argv:
        d=pd.read_csv(P.parent/'results/hypotheses.csv')
        d=d[d.network.isin(models)&d.family.isin(['F17P','percent'])&d.variant.isin(labels)&(d.network==d.base)]
        d=d[(d.reference==ref)|((d.variant=='Separate')&d.reference.isin(['Mean','Current']))]
        d.to_csv(path,index=False)
    d=pd.read_csv(path)
    assert len(d)==(24 if i==16 else 40)
    fig,axs=plt.subplots(2,2,figsize=(9.2,6.7 if i==16 else 8.2))
    fig.subplots_adjust(left=.19,right=.97,bottom=.14,top=.815,hspace=.57,wspace=.19)
    fig.text(.04,.95,title,fontsize=16,weight='bold')
    fig.text(.04,.904,f'Component RMSE change relative to {ref} (%)     ·     Negative values indicate lower error',color='#41464B')
    for j,m in enumerate(models):
        fig.text(.04+.22*j,.86,m.upper() if m!='transformer' else 'Transformer',color=colors[m],weight='bold')
    ticks=[(v,ref) for v in labels]
    if i==17:ticks.extend([('Separate','Mean'),('Separate','Current')])
    for index,(ax,a) in enumerate(zip(axs.flat,['vN','vE','vD','q'])):
        ax.set_title(('Beat mean' if index<2 else 'Fixed harmonics')+'   /   '+a,loc='left',fontsize=11,weight='bold')
        ax.axvline(0,color='#555A60',lw=1)
        if i==17:ax.axhspan(2.5,4.5,color='#F0F2F4')
        for k,(v,b) in enumerate(ticks):
            for j,m in enumerate(models):
                r=d[(d.axis==a)&(d.network==m)&(d.reference==b)&(d.variant==v)].iloc[0]
                y=k+(j-.5)*.33
                ax.plot([r.lo,r.hi],[y,y],color=colors[m],lw=1.7)
                ax.scatter(r.estimate,y,color=colors[m],marker=['o','s'][j],s=33,edgecolors='white',linewidths=.6,zorder=5)
        ax.set_ylim(len(ticks)-.5,-.5)
        ax.set_yticks(range(len(ticks)),[v if b==ref else f'{v} vs {b}' for v,b in ticks] if index%2==0 else [])
        ax.tick_params(length=0,pad=5,labelsize=9)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:+g}%' if x else '0%'))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis='x',color='#CCD0D4',lw=.5)
        ax.set_axisbelow(True)
        ax.margins(x=.09)
    fig.text(.04,.064,'Points show percent changes in three-seed mean RMSE. Lines show pointwise 95% paired flight bootstrap intervals.',fontsize=9)
    fig.text(.04,.032,'Shaded rows use the named comparator in a separate paired contrast.' if i==17 else
             'H = initial measured history. R = earlier rollout positions. Each restriction was trained separately.',fontsize=9)
    for ext in ['pdf','png']:fig.savefig(P/f'e{i}.{ext}',dpi=240)
    plt.close(fig)
