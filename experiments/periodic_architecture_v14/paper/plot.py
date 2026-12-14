"""Standalone plotting with only the adjacent CSV files."""
from pathlib import Path
import os
here=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(here.parent/'cache/mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
colors={'tcn':'#008765','transformer':'#AC4684'}
labels={'tcn':'TCN','transformer':'Transformer'}
ink='#1B2B3A'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#BDC7CE','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
    'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42,'axes.titleweight':'bold'})
def finish(fig,name):
    for ext in ['pdf','png']:
        fig.savefig(here/(name+'.'+ext),dpi=220,bbox_inches='tight',pad_inches=.14,facecolor='white')
    plt.close(fig)
def title(fig,a,b):
    fig.text(.035,.96,a,fontsize=14,weight='bold')
    fig.text(.035,.905,b,fontsize=9)
def grid(ax):
    ax.grid(axis='y',color='#E1E7EB',linewidth=.7)
    ax.set_axisbelow(True)
    ax.axhline(0,c='#97A9B5',lw=.9)
def legend(fig,styles):
    handles=[Line2D([],[],color=c,marker='o',label=labels[m]) for m,c in colors.items()]
    handles+=[Line2D([],[],color=ink,ls=style,marker=mark,label=text) for text,style,mark in styles]
    fig.legend(handles=handles,ncol=4,frameon=False,loc='upper left',bbox_to_anchor=(.025,.89))
def reset():
    d=pd.read_csv(here/'reset.csv')
    fig,axes=plt.subplots(1,2,figsize=(10.4,5.3))
    fig.subplots_adjust(left=.08,right=.98,bottom=.28,top=.72,wspace=.2)
    title(fig,'Rollout length and the benefit of predicting beat averages','B = MSE(C1 → AVG) − MSE(C2). Positive values favor C2. Both training and evaluation span 2 s.')
    legend(fig,[('State reset','-','o'),('State reset + re-encoding','--','s')])
    for ax,axis,label in zip(axes,['p','q'],['(a)   Roll rate  p','(b)   Pitch rate  q']):
        grid(ax)
        ax.set_title(label,loc='left')
        for m,c in colors.items():
            for mode,style in [('history','--s'),('state','-o')]:
                g=d.query('axis==@axis and effect=="B" and model==@m and mode==@mode').sort_values('k')
                assert len(g)==6
                x=g.k.values*20
                ax.plot(x,1000*g.value,style,color=c,ms=4,lw=1.6,mfc=c if mode=='state' else 'white')
                if mode=='state':ax.fill_between(x,g.lo.values*1000,g.hi.values*1000,color=c,alpha=.13,lw=0)
        ax.set_xscale('log')
        ax.set_xticks(x,[str(int(v)) for v in x])
        ax.set_xlabel('Reset interval (ms, log scale)',labelpad=6)
        ax.set_ylim(bottom=0)
        for j,k in enumerate([1,100]):
            r=d.query('axis==@axis and effect=="D" and k==@k and mode=="state"').iloc[0]
            txt=f'K = {k:<3}     {1000*r.value:+.2f}   [{1000*r.sim_lo:+.2f}, {1000*r.sim_hi:+.2f}]'
            ax.text(.02,-.35-j*.10,txt,transform=ax.transAxes,fontfamily='monospace',fontsize=8.5)
    axes[0].set_ylabel('B   [10⁻³ (rad/s)²]',labelpad=6)
    fig.text(.035,.015,'State reset only: bands show pointwise 95% CIs. Endpoint labels give D = B(Transformer) − B(TCN) with simultaneous 95% CIs.',fontsize=8.5)
    finish(fig,'reset')
def history():
    d=pd.read_csv(here/'history.csv')
    fig,axes=plt.subplots(1,3,figsize=(11,4.8))
    fig.subplots_adjust(left=.085,right=.99,bottom=.2,top=.71,wspace=.31)
    title(fig,'History representation across forecast intervals','H = score(C2) − score(C3). Positive values favor AVG history. Negative values favor RAW history.')
    legend(fig,[('Autonomous','-','o'),('Measured state at every step','--','s')])
    for ax,n in zip(axes,[25,50,100]):
        grid(ax)
        ax.set_title(f'Training horizon   {n/50:g} s',loc='left')
        for i,(m,c) in enumerate(colors.items()):
            for j,k in enumerate([100,1]):
                g=d.query('steps==@n and k==@k and model==@m').sort_values('start')
                assert len(g)==4
                x=np.arange(4)+(2*i+j-1.5)*.06
                y=g.value.values
                ax.errorbar(x,y,yerr=[y-g.lo.values,g.hi.values-y],fmt='--s' if j else '-o',color=c,lw=1.4,
                            ms=4,capsize=2,mfc='white' if j else c,elinewidth=1)
        ax.set_xticks(np.arange(4),['0–0.2','0.2–0.5','0.5–1','1–2'],fontsize=8)
        ax.set_xlabel('Forecast interval (s)',labelpad=7)
        ax.margins(x=.1,y=.14)
    axes[0].set_ylabel('H   (dimensionless)',labelpad=7)
    fig.text(.035,.015,'Each panel has its own vertical scale. Bars show pointwise 95% paired flight-bootstrap CIs. Development cohort, 27 flights.',fontsize=8.5)
    finish(fig,'history')
def tradeoff():
    d=pd.read_csv(here/'tradeoff.csv')
    fig,ax=plt.subplots(figsize=(11,4.4))
    ax.set_axis_off()
    title(fig,'AVG gains and RAW costs under added supervision','B = original C1 → AVG minus C2. U = gain from added AVG loss. R = remaining gap to C2. Costs are new minus original.')
    fig.subplots_adjust(top=.86,left=.035,right=.99,bottom=.15)
    cols=[.01,.16,.22,.355,.515,.67,.86]
    for x,name in zip(cols,['Backbone','Axis','B','U [95% CI]','R [95% CI]','Fixed cost [95% CI]','RAW ΔRMSE']):
        ax.text(x,.9,name,weight='bold',transform=ax.transAxes)
    for i,(m,c) in enumerate(colors.items()):
        for j,axis in enumerate('pqr'):
            y=.78-(3*i+j)*.13
            ax.axhline(y+.078,c='#CFD9DE',lw=.8)
            ax.text(cols[0],y,labels[m] if not j else '',color=c,weight='bold',transform=ax.transAxes)
            ax.text(cols[1],y,axis,transform=ax.transAxes)
            for x,e in zip(cols[2:],['B','U','R','fixed_cost','RAW_cost']):
                row=d.query('model==@m and axis==@axis and effect==@e').iloc[0]
                text=f'{row.value*1000:+.2f}'
                if e not in ['B','RAW_cost']:text+=f'  [{row.lo*1000:.2f}, {row.hi*1000:.2f}]'
                ax.text(x,y,text,fontsize=8,transform=ax.transAxes)
    fig.text(.035,.085,'B, U, R and fixed harmonic MSE cost in 10⁻³ (rad/s)². RAW RMSE change in 10⁻³ rad/s. Brackets give pointwise paired 95% CIs.')
    fig.text(.035,.025,'Development cohort, 27 flights. The fixed component uses orders 1–3 on accepted complete beats. Positive cost means higher error.')
    finish(fig,'tradeoff')
if __name__=='__main__':
    reset();history()
    if (here/'tradeoff.csv').exists():tradeoff()
