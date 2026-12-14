"""Rebuild both candidate figures solely from the published lightweight tables."""
from setup12 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

PAPER=HERE/'paper'
COLORS=['#026778','#c24b23']
INK='#152937'
LABEL=['Development','Historical projection']
TEX=[r'$v_N$',r'$v_E$',r'$v_D$',r'$p$',r'$q$',r'$r$']
plt.rcParams.update({'font.size':9,'axes.titlesize':9,'axes.titleweight':'bold','axes.titlecolor':INK,
    'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#a2b0bb',
    'axes.linewidth':.65,'xtick.labelsize':8,'xtick.major.size':3,'ytick.major.size':0})


def finish(fig,name,df):
    df.to_csv(PAPER/(name+'.csv'),index=False)
    for ext in ['pdf','png']:
        fig.savefig(PAPER/(name+'.'+ext),dpi=210,bbox_inches='tight',pad_inches=.07)
    plt.close(fig)


def marker(i,label):
    return Line2D([],[],color=COLORS[i],marker=['o','s'][i],markersize=4,
                  mfc=COLORS[i] if not i else 'white',label=label,lw=1.1)


def point(ax,i,y,r):
    ax.plot([r.lo,r.hi],[y,y],lw=1.3,c=COLORS[i],solid_capstyle='round')
    ax.plot(r.estimate,y,marker=['o','s'][i],markersize=4.2,markeredgewidth=1.1,
            color=COLORS[i],markerfacecolor='white' if i else COLORS[i])


def signals():
    from paired import weights
    cols=['P','raw_r2','stability','fixed_rms']
    titles=['Within-beat share','RAW variation','Adjacent beats','Fixed RMS']
    subtitles=['Fraction P','Fraction explained','Correlation','m/s  |  rad/s']
    rows=[]
    for pop in POPS:
        file=pd.read_csv(RES/pop/'signals_flight.csv')
        w,fl,_=weights(pop)
        for axis in AXES:
            vals=file.query('axis==@axis').set_index('flight').loc[fl,cols].values
            for metric,value,(lo,hi) in zip(cols,vals.mean(0),np.quantile(w[-10000:]@vals,[.025,.975],axis=0).T):
                rows.append(dict(population=pop,axis=axis,metric=metric,estimate=value,lo=lo,hi=hi))
    data=pd.DataFrame(rows)
    fig,panels=plt.subplots(1,4,figsize=(7.2,2.95))
    fig.subplots_adjust(left=.051,right=.97,bottom=.23,top=.80,wspace=.27)
    for j,ax in enumerate(panels):
        ax.axhline(2.5,color='#b7c3ca',lw=.8)
        for k in [2,4]:ax.axhspan(k-.44,k+.44,color='#edf4f5',lw=0)
        ax.set_yticks(range(6),TEX if j==0 else ['']*6)
        ax.set_ylim(5.6,-.6)
        ax.set_title(titles[j],pad=6)
        ax.set_xlabel(subtitles[j],fontsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis='x',lw=.6,c='#d2dbde')
        if j==3:
            ax.set(xlim=(0,.55),xticks=[0,.25,.5])
            for y,unit in [(1,'m/s'),(4,'rad/s')]:
                ax.text(1.02,y,unit,transform=ax.get_yaxis_transform(),rotation=90,ha='left',va='center',fontsize=8)
            ax.set_xlabel('Native units')
        else:ax.set(xlim=(0,1.03),xticks=[0,.5,1])
        for r in data[data.metric==cols[j]].itertuples():
            i=list(POPS).index(r.population)
            point(ax,i,AXES.index(r.axis)+[-.13,.13][i],r)
    fig.legend(handles=[marker(i,l) for i,l in enumerate(LABEL)],loc='upper center',ncol=2,frameon=False)
    finish(fig,'motion',data)


def factors():
    frames=[]
    for pop in POPS:
        df=pd.read_csv(RES/pop/'primary.csv').query("family=='direct'").copy()
        frames.append(df.assign(population=pop))
    data=pd.concat(frames)
    fig,panels=plt.subplots(4,2,figsize=(7.2,5.1))
    fig.subplots_adjust(left=.18,right=.98,bottom=.116,top=.834,hspace=.68,wspace=.22)
    axes=['vN','vE','vD','q']
    for k,axis in enumerate(axes):
        for col,contrast in enumerate(['FU-RU','RC-RU']):
            ax=panels[k,col]
            if k==0:
                ax.set_title(['Flatten history   (FU − RU)','Fix memory   (RC − RU)'][col],pad=9)
            if col==0:
                name=TEX[AXES.index(axis)]+' '+('mean' if k<2 else 'fixed')
                unit='(m/s)²' if k<3 else '(rad/s)²'
                ax.text(-.25,.5,name+'\n'+unit,transform=ax.transAxes,va='center',ha='right',fontsize=8.5)
            ax.axvline(0,color='#606f78',lw=.9)
            ax.set_yticks([0,1],['GRU','LSTM'] if col==0 else ['',''],fontsize=8)
            ax.set_ylim(1.55,-.55)
            ax.xaxis.set_major_locator(MaxNLocator(5,steps=[1,2,2.5,5,10]))
            ax.grid(axis='x',color='#e2e8ea',lw=.6)
            sel=data[(data.axis==axis)&(data.contrast==contrast)]
            m=min(sel.sim_lo.min()*1000,0);n=max(sel.sim_hi.max()*1000,0)
            ax.set_xlim(m-.08*(n-m),n+.08*(n-m))
            for r in sel.itertuples():
                i=list(POPS).index(r.population)
                point(ax,i,R.index(r.network)+[-.16,.16][i],pd.Series(dict(
                    estimate=r.estimate*1000,lo=r.sim_lo*1000,hi=r.sim_hi*1000)))
    fig.legend(handles=[marker(i,l) for i,l in enumerate(LABEL)],loc='upper center',ncol=2,frameon=False)
    fig.text(.56,.008,'Δ MSE × 10³   ·   Positive values favor RU   ·   95% simultaneous intervals',ha='center',fontsize=8.5)
    finish(fig,'mechanisms',data[['population','network','axis','contrast','metric','estimate','sim_lo','sim_hi']])


if __name__=='__main__':
    signals()
    factors()
