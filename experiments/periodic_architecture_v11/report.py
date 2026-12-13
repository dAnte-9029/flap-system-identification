"""Create the two paper figures and the machine-readable hypothesis ledger."""
import os
from core import *
os.environ.setdefault('MPLCONFIGDIR',str(CACHE/'mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PAPER=HERE/'paper'
NAMES={'development':'Development','historical_holdout':'Historical holdout'}
COLORS=['#087c78','#c45b21']
INK='#162e49'
plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.spines.left':False,'axes.edgecolor':'#adc0cc','axes.labelcolor':INK,
                     'text.color':INK,'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42})


def save(fig,table,name):
    table.to_csv(PAPER/f'{name}.csv',index=False)
    for ext in ['pdf','png']:
        fig.savefig(PAPER/f'{name}.{ext}',dpi=200,bbox_inches='tight',pad_inches=.09)
    plt.close(fig)


def components(d):
    fig,axs=plt.subplots(1,4,figsize=(10.1,3.05),sharey=True)
    fig.subplots_adjust(left=.16,right=.99,bottom=.27,top=.77,wspace=.22)
    records=[]
    for j,(axis,component) in enumerate(CFG['E9'].items()):
        ax=axs[j]
        ax.set_title(axis+'   /   '+('Cycle mean' if component=='slow' else 'Fixed H1–3'),fontsize=10,weight='bold')
        ax.set_xlabel('MSE gap   '+('(rad/s)²' if axis=='q' else '(m/s)²'))
        ax.set_xlim(0,.205 if component=='slow' else .15)
        ax.set_xticks([0,.05,.1,.15]+([.2] if component=='slow' else []))
        ax.set_ylim(-.45,3.45)
        ax.axhspan(-.45,1.5,color='#eff4f7',zorder=-2)
        ax.grid(axis='x',lw=.5,color='#c7d4dc')
        ax.tick_params(length=0,pad=5)
        for pi,pop in enumerate(POPS):
            for ri,r in enumerate(R):
                y=3-2*pi-ri
                m,k=(r,'mlp') if component=='slow' else ('mlp',r)
                for ti,term in enumerate(['total',component]):
                    rec=d.loc[(pop,axis,m,k,term)]
                    records.append(dict(population=pop,axis=axis,ref=m,other=k,term=term,**rec.to_dict()))
                    val=rec.estimate
                    ax.errorbar(val,y+.11-ti*.22,xerr=[[val-rec.lo],[rec.hi-val]],
                                color=[INK,COLORS[0]][ti],fmt=['o','s'][ti],ms=4,capsize=2,lw=1.25)
    axs[0].set_yticks([3,2,1,0],['Dev.    GRU','Dev.    LSTM','Hist.    GRU','Hist.    LSTM'])
    fig.legend([Line2D([],[],marker=m,color=c,lw=1.4) for m,c in [('o',INK),('s',COLORS[0])]],
               ['Eligible-cycle gap','Specified component'],loc='upper center',ncol=2,frameon=False)
    fig.text(.55,.025,'Positive favors MLP on vN and vE, recurrent model on q and vD. Bars show pointwise 95% intervals.',
             ha='center',fontsize=8.5)
    save(fig,pd.DataFrame(records),'components')


def paths(t):
    fig,axs=plt.subplots(2,4,figsize=(10.1,4.55),sharey=True)
    fig.subplots_adjust(left=.13,right=.99,bottom=.18,top=.82,hspace=.34,wspace=.16)
    grid=[('q','gru'),('q','lstm'),('vN','mlp'),('vE','mlp')]
    records=[]
    for pi,pop in enumerate(POPS):
        for j,(axis,m) in enumerate(grid):
            ax=axs[pi,j]
            if not pi:
                ax.set_title(f'{axis}   /   vs {m.upper()}',fontsize=10,weight='bold')
            ax.set_xticks(range(3),['L','S','A'])
            ax.set_xlim(-.24,2.24)
            ax.set_ylim(-103,103)
            ax.set_yticks([-100,-50,0,50,100])
            ax.grid(axis='y',color='#d3dee5',lw=.5)
            ax.axhline(0,lw=1,color=INK)
            ax.tick_params(length=0,pad=4)
            if not j:
                ax.set_ylabel(NAMES[pop]+'\nRelative gap (%)',fontsize=9)
            for i,k in enumerate(LEADS):
                y=[]
                for h,term in enumerate('LSA'):
                    r=t.loc[(pop,axis,m,k,term)]
                    denom=sum(t.loc[(pop,axis,b,'self',term),'estimate'] for b in [m,k])
                    relative=100*r.estimate/denom
                    y.append(relative)
                    resolved=r.sim_lo*r.sim_hi>0
                    records.append(dict(population=pop,axis=axis,ref=m,other=k,term=term,
                                        denominator=denom,relative=relative,resolved=resolved,**r.to_dict()))
                    ax.plot(h+.04*(2*i-1),relative,['o','s'][i],ms=5,mec=COLORS[i],
                            mfc=COLORS[i] if resolved else 'white',zorder=4)
                ax.plot(np.arange(3)+.04*(2*i-1),y,lw=1.5,color=COLORS[i],ls=['-','--'][i])
    fig.legend([Line2D([],[],color=c,marker=m,ls=l) for c,m,l in
                [(COLORS[0],'o','-'),(COLORS[1],'s','--'),(INK,'o','None')]],
               ['TCN','Transformer','Filled if simultaneous 95% interval excludes zero'],
               loc='upper center',ncol=3,frameon=False)
    fig.legends[0].legend_handles[-1].set_markerfacecolor(INK)
    fig.text(.55,.065,'L   Local step               S   Sum of local increments               A   Autonomous rollout',ha='center')
    fig.text(.55,.008,'100 × (reference − candidate) / (reference + candidate) in MSE. Positive favors the candidate.',
             ha='center',fontsize=8.5)
    save(fig,pd.DataFrame(records),'paths')


def publish():
    PAPER.mkdir(exist_ok=True)
    def read(name):
        return pd.concat([pd.read_csv(RES/pop/name).assign(population=pop) for pop in POPS],ignore_index=True)
    idx=['population','axis','ref','other','term']
    d=read('e9_pairs.csv').set_index(idx).sort_index()
    e=read('e10_effects.csv')
    t=read('e11_modes.csv').set_index(idx).sort_index()
    components(d)
    paths(t)
    e[e.primary].to_csv(PAPER/'intervention_intervals.csv',index=False)
    evidence=[]
    def add(pop,h,axis,ref,k,test,stat,conclusion,sim=False):
        lo,hi=(stat.sim_lo,stat.sim_hi) if sim else (stat.lo,stat.hi)
        evidence.append(dict(population=pop,hypothesis=h,axis=axis,ref=ref,other=k,test=test,
                             estimate=stat.estimate,lower=lo,upper=hi,interval='simultaneous' if sim else 'pointwise',
                             same=stat.same,n=stat.n,loo_min=stat.loo_min,loo_max=stat.loo_max,
                             seed17=stat.seed17,seed29=stat.seed29,seed43=stat.seed43,decision=conclusion))
    for pop in POPS:
        for axis,c in CFG['E9'].items():
            for r in R:
                m,k=(r,'mlp') if c=='slow' else ('mlp',r)
                rows=d.loc[pop,axis,m,k]
                ok=rows.loc['total'].lo>0 and rows.loc['above_half'].lo>0
                for term in ['total',c,'above_half']+(['fixed_minus_slow'] if axis=='vD' else []):
                    add(pop,'H10' if axis!='vD' else 'H10-vD',axis,m,k,term,rows.loc[term],
                        '支持过半' if ok else '不足以判定过半')
        for r in R:
            group=e[(e.population==pop)&e.primary&(e.ref==r)]
            assert len(group)==3
            decision='支持' if (group.sim_lo>0).all() else '仅支持误差增加和差距收窄' if (
                group[group.term=='L'].sim_lo>0).all() else '证据不足'
            for stat in group.itertuples():
                add(pop,'H11','q',r,stat.other,stat.term,stat,decision,True)
            for axis in ['vN','vE']:
                g=e.query("population==@pop and period=='full' and input_axis==@axis and axis==@axis and ref=='mlp' and other==@r and term in ['L','K']")
                assert len(g)==2
                decision='支持' if (g.lo>0).all() else '反向' if (g.hi<0).any() else '证据不足'
                for stat in g.itertuples():
                    add(pop,'H11-horizontal',axis,'mlp',r,stat.term,stat,decision)
        for axis,refs in CFG['E11']['primary'].items():
            for m,k in itertools.product(refs,LEADS):
                group=t.loc[pop,axis,m,k].loc[list('LSA')]
                signs=''.join('+' if row.sim_lo>0 else '-' if row.sim_hi<0 else '?' for row in group.itertuples())
                label={'--+':'读回后反转','-++':'累加时已反转','+-+':'局部领先，累加落后，读回再领先',
                       '+++':'三阶段均领先'}.get(signs,'阶段未完全分辨')
                for term,row in group.iterrows():
                    add(pop,'H12',axis,m,k,term,row,signs+' '+label,True)
    pd.DataFrame(evidence).to_csv(RES/'hypotheses.csv',index=False)
    print('two figures, paired intervention table and',len(evidence),'evidence rows')
