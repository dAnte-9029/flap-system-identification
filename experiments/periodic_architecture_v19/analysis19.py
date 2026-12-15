"""V12 centered maximum standardized deviation across the eight primary tests."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
AXES=['vN','vE','vD','p','q','r']
COMP=['vN_mean','vE_mean','vD_fixed','q_fixed']
MODELS=['tcn','transformer']
SEEDS=[17,29,43]
VAR=['Multi','Short','Coarse','Full']


def metrics(x):
    # [draw, seed, component], or [seed, component]
    a=x[...,:2].mean(-1)
    p=x[...,2:].mean(-1)
    return a,p


def analyze():
    df=pd.read_parquet(ROOT/'flight_seed.parquet')
    hold=pd.read_parquet(ROOT.parent/'periodic_architecture_v7/results/development/statistics_all.parquet').query(
        "model=='persistence' and path=='raw_hold' and scope=='full' and horizon==2 and kind=='rmse'").set_index('metric').loc[AXES,'value'].to_numpy()
    flights=sorted(df.flight.unique())
    assert len(flights)==27 and len(df)==27*21*6
    ix=np.random.default_rng(17).integers(27,size=(2000,27))
    w=np.vstack([np.ones(27),[np.bincount(i,minlength=27) for i in ix]])/27
    rows=[]; tests=[]; draws=[]
    for m in MODELS:
        rms={}
        raw={}
        variants=VAR[:3] if m=='tcn' else VAR
        for v in variants:
            sub=df[(df.network==m)&(df.variant==v)].set_index(['flight','seed','axis'],verify_integrity=True)
            def cube(col,axes):
                idx=pd.MultiIndex.from_product([flights,SEEDS,axes])
                return sub.loc[idx,col].to_numpy().reshape(27,3,len(axes))
            x=np.concatenate([cube('slow',['vN','vE']),cube('fixed',['vD','q'])],axis=2)
            rms[v]=np.sqrt(np.einsum('df,fsc->dsc',w,x))
            raw[v]=np.sqrt(cube('full',AXES).mean(0)).mean(0)
        for v in variants:
            center=rms[v].mean(1)
            delta=100*(center/rms['Multi'].mean(1)-1)
            seed=100*(rms[v][0]/rms['Multi'][0]-1)
            a,p=metrics(delta)
            sa,sp=metrics(seed)
            row=dict(network=m,variant=v,A=a[0],P=p[0],normalized_error_score=(raw[v]/hold).mean())
            for j,c in enumerate(COMP):
                row[c]=center[0,j]
                row[c+'_pct']=delta[0,j]
                row[c+'_lo'],row[c+'_hi']=np.quantile(delta[1:,j],[.025,.975])
                for s,val in zip(SEEDS,seed[:,j]):
                    row[f'{c}_pct_s{s}']=val
                if m=='transformer':
                    row[c+'_vs_full_pct']=100*(center[0,j]/rms['Full'][0,:,j].mean()-1)
            row.update(zip(['RAW_'+c for c in AXES],raw[v]))
            rows.append(row)
            if v in ['Short','Coarse']:
                contrasts=[('A',a,sa),('A-P',a-p,sa-sp)] if v=='Short' else [('P',p,sp),('P-A',p-a,sp-sa)]
                for name,x,sval in contrasts:
                    tests.append(dict(network=m,variant=v,stat=name,**dict(zip(['s17','s29','s43'],sval))))
                    draws.append(x)
    x=np.stack(draws,1)
    assert x.shape==(2001,8) and np.isfinite(x).all()
    se=x[1:].std(0,ddof=1)
    assert (se>0).all()
    k=np.quantile(np.abs((x[1:]-x[0])/se).max(1),.95)
    t=pd.DataFrame(tests).assign(estimate=x[0],sim_lo=x[0]-k*se,sim_hi=x[0]+k*se,critical=k)
    t.to_csv(ROOT/'tests.csv',index=False)
    table=pd.DataFrame(rows)
    table.to_csv(ROOT/'results.csv',index=False)
    print(t.to_string(index=False))
    print(table[['network','variant','A','P',*COMP,*[a+'_pct' for a in COMP],'normalized_error_score']].to_string(index=False))
    plot(table)


def plot(table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.spines.left':False,
                         'text.color':'#203345','axes.edgecolor':'#acb5bf','axes.labelcolor':'#203345'})
    fig,axs=plt.subplots(1,2,figsize=(7.3,3.05),sharex=True,sharey=True)
    fig.subplots_adjust(left=.235,right=.975,top=.82,bottom=.25,wspace=.14)
    for ax,m,name,color in zip(axs,MODELS,['TCN','Transformer'],['#019374','#9256a2']):
        ax.set_title(name,color=color,weight='bold',fontsize=11)
        ax.axvline(0,color='#485866',lw=1)
        ax.axhline(1.5,color='#c6cfd8',ls='--',lw=.8)
        ax.grid(axis='x',alpha=.22)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y',length=0,pad=7)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        for v,dy,marker,c in [('Short',.14,'o','#2171b5'),('Coarse',-.14,'s','#d45921')]:
            row=table.query('network==@m and variant==@v').iloc[0]
            x=np.array([row[a+'_pct'] for a in COMP])
            y=np.arange(3,-1,-1)+dy
            ax.hlines(y,[row[a+'_lo'] for a in COMP],[row[a+'_hi'] for a in COMP],color=c,lw=1.6)
            ax.plot(x,y,marker,ms=5,mec='white',mew=.5,color=c,label=v)
        ax.set_ylim(-.52,3.52)
    axs[0].set_yticks([3,2,1,0],[r'$v_N$  Wingbeat average',r'$v_E$  Wingbeat average',
                                  r'$v_D$  Fixed harmonic',r'$q$  Fixed harmonic'])
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=2,bbox_to_anchor=(.60,1.03))
    fig.text(.60,.10,'RMSE change relative to Multi (%)',ha='center')
    fig.text(.60,.026,'Pointwise 95% intervals   ·   Positive values indicate higher error',ha='center',fontsize=8)
    fig.savefig(ROOT/'access.pdf',bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    analyze()
