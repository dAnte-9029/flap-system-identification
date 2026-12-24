import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

r=pd.read_csv('contrasts.csv')
r=r[(r.support=='TS')&(r.unit=='raw')&r.period.str.isdigit()]
s=pd.read_csv('fit_steps.csv').query("fit=='main'")
fig,axes=plt.subplots(3,2,figsize=(11,9),sharex=True,layout='constrained')
colors=['#136c71','#be5724','#544991']
for col,axis in enumerate('pq'):
    ax=axes[:,col]
    ax[0].set_title(axis+'   /   '+['roll rate','pitch rate'][col],loc='left',weight='bold',fontsize=15)
    for f,color in enumerate(colors):
        a=s[(s.axis==axis)&(s.fold==f)]
        ax[0].plot(a.ms,a.U,color=color,lw=.85,alpha=.52)
        ax[0].plot(a.ms,a.E,color=color,lw=2,label=f'Fold {f}')
    ax[0].set_ylim(0,1.04)
    for name,index,color in [('A-B',1,'#969ca6'),('A-D',1,colors[1]),('A-E',1,colors[0]),('D-E',2,colors[0])]:
        a=r[(r.axis==axis)&(r['diff']==name)]
        x=a.period.astype(int).to_numpy()
        ax[index].plot(x,a['mean'],color=color,lw=1.9,label=name,ls='--' if name=='A-D' else '-')
        if name=='D-E':
            ax[index].fill_between(x,a.lo.to_numpy(),a.hi.to_numpy(),color=color,alpha=.14)
    for h in ax:
        h.spines[['right','top','left']].set_visible(False)
        h.grid(axis='y',alpha=.2)
        h.set_xlim(20,1000)
        h.set_xticks([20,200,500,750,1000])
        h.yaxis.set_major_locator(MaxNLocator(5))
        if h!=ax[0]:
            h.axhline(0,color='#333333',lw=.75)
    ax[2].set_xlabel('Lead time (ms)')
for i,name in enumerate(['Weight   /   E bold, U thin','MSE gain vs A   (rad/s)²','D − E   (rad/s)²']):
    axes[i,0].set_ylabel(name)
    if i:
        low=min(h.get_ylim()[0] for h in axes[i])
        high=max(h.get_ylim()[1] for h in axes[i])
        for h in axes[i]:
            h.set_ylim(low,high)
    axes[i,0].legend(frameon=False,ncol=3,loc='lower left' if i==0 else 'best',fontsize=9)
fig.suptitle('TS   /   4,082 windows   •   12 dates     |     Shading: pointwise 95% date bootstrap',fontsize=12)
fig.savefig('curves.png',dpi=160)
