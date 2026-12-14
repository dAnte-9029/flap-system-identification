"""E25 figure and supplemental table. Run with --csv to redraw from paper CSVs."""
from pathlib import Path
import sys
import subprocess
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

here = Path(__file__).resolve().parent
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9,
                     'text.color':'#162738','axes.labelcolor':'#162738','xtick.color':'#465360'})
colors = ['#12658a','#b24e26','#202d44']
metrics = ['P','K','Delta']
names = ['P','K','Δ']
networks = ['tcn','transformer','diff']
full = ['TCN','Transformer','Transformer − TCN']
groups = ['development','historical_holdout']
fields = ['estimate','lo','hi','sim_lo','sim_hi','seed17','seed29','seed43']
if '--csv' not in sys.argv:
    d = pd.concat([pd.read_parquet(here.parent/'results'/p/'effects.parquet') for p in groups])
    d = d[~d.metric.isin(['A','lambda'])&~d.contrast.isin(['B','D'])]
    d[fields] *= 1000
    d['units'] = '1e-3 (rad/s)^2'
    d.to_csv(here/'S1.csv',index=False)
    d[(d.population==groups[0])&(d.contrast=='C')&d.metric.isin(metrics)].to_csv(here/'E25.csv',index=False)


def save(fig,stem):
    for ext in ['pdf','png']:
        fig.savefig(here/(stem+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.12)
    assert len(subprocess.check_output(['pdfimages','-list',here/(stem+'.pdf')],text=True).splitlines())==2
    plt.close(fig)


data = pd.read_csv(here/'E25.csv').set_index(['axis','model','metric'],verify_integrity=True)
fig,panels = plt.subplots(1,2,figsize=(8.4,4.5))
fig.subplots_adjust(top=.82,bottom=.23,wspace=.2,left=.05,right=.98)
fig.text(.025,.95,'AVG error after a single input correction',fontsize=14,weight='bold')
fig.text(.025,.892,'Development   /   27 flights   /   2,851 windows   /   subtract within-beat residual at 1 s')
for ax,axis,tag in zip(panels,'pq',['a','b']):
    ax.set_title(f'({tag})   {axis} axis',loc='left',weight='bold',fontsize=11)
    ax.spines[:].set_visible(False)
    ax.set(ylim=(-.8,11.9),xlim=(-.51,1.06),yticks=[],xticks=[-.4,-.2,0,.2,.4,.6])
    ax.axvline(0,lw=1,color='#7a8993')
    ax.tick_params(length=0)
    for j,model in enumerate(networks):
        y = 11-4*j
        ax.axhspan(y-.4,y+.5,color='#edf2f5',zorder=2.5)
        ax.text(-.49,y,full[j],va='center',weight='bold',fontsize=8.7)
        for k,col in enumerate(metrics):
            r = data.loc[axis,model,col]
            level = y-.99-k
            ax.text(-.49,level,names[k],va='center',color=colors[k],weight='bold')
            ax.errorbar(r.estimate,level,xerr=[[r.estimate-r.lo],[r.hi-r.estimate]],
                        fmt=['s','o','D'][k],ms=4.8,color=colors[k],capsize=2,lw=1.3)
            mark = '*' if r.verdict in ['positive','negative'] else ''
            ax.text(.74,level,f'{r.estimate:+.3f}'+mark,va='center',color=colors[k],fontsize=8.5)
fig.text(.025,.125,'P   squared response        K   signed cross term        Δ = P + K   (positive means worse)        10⁻³ (rad/s)²')
fig.text(.025,.064,'Bars show paired 95% percentile intervals.  *  Simultaneous 95% interval excludes zero and all seeds agree.',fontsize=8)
save(fig,'E25')

table = pd.read_csv(here/'S1.csv').set_index(['population','contrast','model','axis','metric'],verify_integrity=True)
fig,ax = plt.subplots(figsize=(9.3,11.1))
ax.set(xlim=(0,10),ylim=(-1,54))
ax.axis('off')
ax.text(0,53,'S1    Signed perturbations, recurrence paths and harmonic subset',fontsize=14,weight='bold')
ax.text(0,51.6,'Effects in 10⁻³ (rad/s)²     •     Positive Δ means larger AVG MSE     •     C, H and N use a negative input correction')
rows = [('C','Input −f'),('plus','Input +f'),('minus_plus','(−f) − (+f)'),('base','Base −f'),('both','Both −f'),
        ('both_base','Both − base'),('subC','Subset C'),('H','Subset H'),('N','Subset N'),('H_N','H − N')]
for g,pop in enumerate(groups):
    y = 49.8-24*g
    ax.add_patch(Rectangle((0,y-.45),10,1.15,color='#203951'))
    ax.text(.12,y,['Development    /    27 flights','Historical supplement    /    28 flights'][g],color='white',va='center',weight='bold')
    for j,model in enumerate(networks[:2]):
        start = 2.1+4*j
        ax.text(start+1.85,y-1.25,full[j],ha='center',weight='bold',color=colors[j])
        for a,axis in enumerate('pq'):
            left = start+2*a
            ax.text(left+.87,y-2.47,axis+' axis',ha='center',weight='bold')
            ax.plot([left,left+1.8],[y-2.87]*2,color=colors[j],lw=.75)
    for section in range(2):
        yy = y-3.65-section*12.1
        for j in range(4):
            for k,col in enumerate(names if not section else ['T','I','T + I']):
                ax.text(2.42+2*j+.61*k,yy,col,ha='center',weight='bold')
        for i,(label,name) in enumerate(rows if not section else [('path','Path interaction')]):
            h = yy-1.07*(i+1)
            if i%2==0:
                ax.add_patch(Rectangle((0,h-.46),10,1.02,color='#edf2f5'))
            ax.text(.1,h,name,va='center',fontsize=8.6)
            for j,model in enumerate(networks[:2]):
                for a,axis in enumerate('pq'):
                    fields = ['T','I','net'] if section else ['P','K','J' if label=='both_base' else 'Delta']
                    for k,col in enumerate(fields):
                        r = table.loc[pop,label,model,axis,col]
                        mark = '*' if r.verdict in ['positive','negative'] else ''
                        ax.text(2.42+4*j+2*a+.61*k,h,f'{r.estimate:+.3f}'+mark,
                                ha='center',va='center',fontsize=6.95,weight='bold' if mark else 'normal')
    for j,col in enumerate(['r2','reconstruction']):
        yy = y-17.85-j*1.2
        ax.text(.1,yy,['Interaction power','Reconstruction'][j],va='center',fontsize=8.6)
        for l,model in enumerate(networks[:2]):
            for a,axis in enumerate('pq'):
                r = table.loc[pop,['path','H'][j],model,axis,col]
                ax.text(3+4*l+2*a,yy,f'{r.estimate:+.4f}',ha='center',va='center',fontsize=8.6)
    ax.text(.1,y-20.5,['E23    2,851 windows      /      E24    2,805 windows','E23    3,382 windows      /      E24    3,306 windows'][g],
            color='#405b71',fontsize=8.5)
ax.text(0,3.2,'P is squared response, K the signed error cross term. Contrasts subtract corresponding columns. Both − base uses J difference.',fontsize=8.4)
ax.text(0,2,'T measures input–base overlap. I is the MSE effect of nonadditivity. Interaction power is the mean square of the residual.',fontsize=8.4)
ax.text(0,.8,'Subset C, H and N remove f, h and f − h on common E24 windows. Reconstruction measures the mean of f² − (f − h)².',fontsize=8.4)
ax.text(0,-.4,'*   Stable under the specified family and all three seeds. Unmarked entries include descriptive effects. Intervals are in S1.csv.',fontsize=8.4)
save(fig,'S1')
