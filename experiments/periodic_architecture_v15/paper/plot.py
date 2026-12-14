"""Export paper candidates. Use --csv to redraw from standalone sources."""
from pathlib import Path
import sys,os
here=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(here.parent/'cache/mpl'))
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
green='#008765';purple='#AC4684';ink='#1D3043'
plt.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                    'axes.spines.left':False,'axes.spines.bottom':False,'text.color':ink,'axes.labelcolor':ink,
                    'xtick.color':ink,'ytick.color':ink,'xtick.major.size':0,'ytick.major.size':0})
if '--csv' not in sys.argv:
    d=pd.read_parquet(here.parent/'results/development/effects.parquet')
    for stage in ['E22','E23','E24']:
        z=d[(d.stage==stage)&d.axis.isin(['p','q'])]
        z.to_csv(here/(stage+'.csv'),index=False)
def load(stage):return pd.read_csv(here/(stage+'.csv')).set_index(['route','effect','axis'],verify_integrity=True)
def save(fig,name):
    for ext in ['pdf','png']:
        fig.savefig(here/(name+'.'+ext),bbox_inches='tight',pad_inches=.16,dpi=220)
    plt.close(fig)
def caption(fig,title,note):
    fig.text(.02,.96,title,weight='bold',fontsize=14)
    fig.text(.02,.905,note,fontsize=9)
def forest():
    data=load('E23')
    fig,axs=plt.subplots(1,2,figsize=(10.4,6.2))
    fig.subplots_adjust(left=.21,right=.97,bottom=.16,top=.76,wspace=.19)
    caption(fig,'One correction at 1 s and subsequent beat-average error','Positive U means lower error. Positive X favors Transformer relative to TCN. Only complete post-intervention readouts are scored.')
    color=[green,purple,ink];symbols=['o','s','D']
    handles=[Line2D([],[],color=c,marker=mark,label=name,ls='none') for c,mark,name in zip(color,symbols,
           ['TCN gain U','Transformer gain U','X = Transformer gain − TCN gain'])]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.01,.89),ncol=3,frameon=False)
    for j,ax in enumerate(axs):
        axis='pq'[j]
        ax.set_title(['(a)   Roll rate   p','(b)   Pitch rate   q'][j],loc='left',weight='bold')
        ax.axvline(0,lw=1,color='#52697C')
        ax.set_axisbelow(True);ax.grid(axis='x',c='#DFE6EC',lw=.6)
        for i,route in enumerate(['input','base','both']):
            if i!=1:ax.axhspan(5.5-i*3,8.5-i*3,facecolor='#F1F5F7',zorder=-3)
            for k,z in enumerate('BCD'):
                y=8-i*3-k
                for n,name in enumerate(['TCN_U_','Transformer_U_','X_']):
                    row=data.loc[route,name+z,axis]
                    v,l,h=row[['estimate','lo','hi']].values.astype(float)*1000
                    ax.errorbar(v,y+.21*(1-n),xerr=[[v-l],[h-v]],fmt=symbols[n],ms=4,color=color[n],capsize=2,lw=1.25)
        ax.set_ylim(-.5,8.5);ax.set_yticks(np.arange(8,-1,-1),['B   Mean','C   Residual','D   Full']*3 if not j else [])
        if not j:
            for y,label in [(7,'Input\nonly'),(4,'Base\nonly'),(1,'Both')]:
                ax.text(-.42,y,label,transform=ax.get_yaxis_transform(),va='center',ha='center',weight='bold')
        ax.set_xlabel('AVG MSE reduction   [10⁻³ (rad/s)²]',labelpad=8)
        ax.margins(x=.08)
    fig.text(.02,.025,'Development cohort, 27 flights. Bars show pointwise 95% paired flight-bootstrap intervals. Horizontal scales differ between axes.',fontsize=8.5)
    save(fig,'E23')
def table(stage):
    data=load(stage)
    cont=stage=='E22'
    fig,ax=plt.subplots(figsize=(10.4,5.15))
    fig.subplots_adjust(left=.02,right=.99,bottom=.13,top=.84);ax.axis('off')
    title='Continuous correction across the 2 s forecast' if cont else 'Previous-beat harmonics and the remaining residual'
    note='All corrections act on both network input and accumulation base.' if cont else 'Input only at 1 s. Common subset of 2,805 windows with two qualifying beats on both sensor clocks.'
    caption(fig,title,note)
    headers=['Axis','Condition','TCN   J','Transformer   J','G','TCN   U','Transformer   U','X  [95% CI]']
    xs=[0,.07,.23,.33,.48,.56,.66,.80]
    for x,name in zip(xs,headers):ax.text(x,.94,name,weight='bold',transform=ax.transAxes,fontsize=8.7)
    route='continuous' if cont else 'input'
    keys='ABCD' if cont else 'ACHN'
    names=dict(A='Autonomous',B='Mean',C='Residual',D='Full',H='Harmonics',N='Remainder')
    for j,a in enumerate('pq'):
        for k,z in enumerate(keys):
            y=.83-(j*4+k)*.105
            if k%2==0:ax.axhspan(y-.04,y+.06,color='#F2F6F8')
            suffix=z if cont or z=='A' else 'input_'+z
            def num(r,e):return f'{data.loc[r,e,a].estimate*1000:.3f}'
            values=[a if not k else '',z+'   '+names[z],num('raw_metrics','tcn_J_'+suffix),num('raw_metrics','transformer_J_'+suffix),num(route,'G_'+z)]
            if z=='A':values+=['—']*3
            else:
                r=data.loc[route,'X_'+z,a]
                values+=[num(route,'TCN_U_'+z),num(route,'Transformer_U_'+z),f'{r.estimate*1000:.2f} [{r.lo*1000:.2f}, {r.hi*1000:.2f}]']
            for col,(x,text) in enumerate(zip(xs,values)):
                ax.text(x,y,text,transform=ax.transAxes,color=green if col in [2,5] else purple if col in [3,6] else ink,fontsize=8.2)
    fig.text(.02,.08,'All values in 10⁻³ (rad/s)². J is AVG MSE. G = Transformer − TCN. U = autonomous J − corrected J. X = autonomous G − corrected G.',fontsize=8.5)
    fig.text(.02,.028,'Positive X favors Transformer relative to TCN. Brackets show pointwise 95% paired flight-bootstrap intervals. Development cohort.',fontsize=8.5)
    save(fig,stage)
forest()
for stage in ['E22','E24']:table(stage)
