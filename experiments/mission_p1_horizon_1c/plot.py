from common import pd,here,local,os
os.environ['MPLCONFIGDIR']=str(local/'mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

colors=['#12696b','#c14820','#7252a4','#997006']
steps={case:pd.read_csv(here/f'{case}_steps.csv.gz') for case in 'ABC'}

def row(axs,case,groups,series):
    data=steps[case]
    for ax,(axis,title,curves) in zip(axs,groups):
        ax.axhline(0,color='#6b727b',lw=.8)
        for edge in (210,510):
            ax.axvline(edge,color='.8',lw=.8)
        for (method,item),color,(label,style) in zip(curves,colors,series):
            z=data[(data.axis==axis)&(data.method==method)&(data['item']==item)]
            assert z.period.tolist()==list(range(20,1001,20))
            ax.plot(z.period,z['mean'],style,color=color,lw=1.6,label=label)
        ax.set_title(title,loc='left',fontweight='bold',fontsize=11)
        ax.grid(axis='y',alpha=.2)
        ax.spines[['right','top']].set_visible(False)
        ax.set_xlim(20,1000)
        ax.legend(fontsize=8,ncol=2,frameon=False)
        ax.set_ylabel('MSE gain '+('(m/s)²' if axis=='xy' else '(rad/s)²'))

fig,ax=plt.subplots(2,3,figsize=(14,6.5),layout='constrained',sharex=True)
targets=[('p','H'),('q','H'),('xy','L')]
row(ax[0],'A',[(a,a+'  |  '+x+' with and without R',
                [(e,t+x) for t in 'GV' for e in ['ridge','rbf']]) for a,x in targets],
    [('ridge G','-'),('RBF G','-'),('ridge V','--'),('RBF V','--')])
row(ax[1],'C',[(a,a+'  |  '+x+' sources', [('ridge',x) for x in ['own-full','other-full','joint']])
               for a,x in targets],[('add other','-'),('add own','-'),('joint','--')])
fig.supxlabel('Lead time (ms)')
fig.savefig(here/'representation.png',dpi=160)
plt.close(fig)

fig,ax=plt.subplots(3,2,figsize=(11,9),layout='constrained',sharex=True)
for axs,mode in zip(ax,['fixed','refit','ref']):
    labels=['both held','drive only','direct only','recorded'] if mode=='ref' else [
        'predicted','rotation measured','common measured','both measured']
    row(axs,'B',[(a,a+'  |  VH  '+mode,[(mode,'VH'+b) for b in ['00','01','10','11']])
                 for a in ['p','q']],list(zip(labels,['-','--',':','-.'])))
fig.supxlabel('Lead time (ms)')
fig.savefig(here/'diagnostics.png',dpi=160)
