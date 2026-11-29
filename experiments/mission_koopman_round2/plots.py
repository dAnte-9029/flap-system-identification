import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import OUT, AXES

COLORS={'koopman':'#265791','nonlinear':'#bb5029','no_consistency':'#208a72','no_hidden':'#6b6874'}


def frozen():
    step=pd.read_csv(OUT/'step_profiles.csv.gz').query("sample=='supported' and sign==1")
    panels=[('roll_sp','roll','Roll (deg)',180/np.pi),('pitch_sp','pitch','Pitch (deg)',180/np.pi),
            ('thrust','vD','Down velocity (m/s)',1)]
    fig,axes=plt.subplots(1,3,figsize=(10.6,3.1),layout='constrained')
    for ax,(channel,axis,units,scale) in zip(axes,panels):
        for name in ['koopman','nonlinear']:
            data=step.query('model==@name and channel==@channel').groupby(['time','stat'])[axis].mean().unstack()*scale
            if name=='nonlinear':
                ax.fill_between(data.index,data.p10,data.p90,alpha=.14,color=COLORS[name],linewidth=0)
            ax.plot(data.index,data['mean'],color=COLORS[name],label=name)
        ax.axhline(0,color='.45',lw=.7)
        ax.set(title=channel,xlabel='Time (s)',ylabel=units);ax.grid(alpha=.16)
    axes[0].legend(frameon=False)
    fig.savefig(OUT/'frozen_steps.png',dpi=180)
    plt.close(fig)

    d=pd.read_csv(OUT/'bands.csv').groupby(['model','band'])[AXES].mean()
    bands=['slow','fund_band','second_band','high']
    fig,axes=plt.subplots(1,2,figsize=(10.6,3.8),layout='constrained')
    for ax,m in zip(axes,['koopman','nonlinear']):
        pct=d.loc[m].loc[bands]/d.loc[m].loc['total']*100
        im=ax.imshow(pct,cmap='YlGnBu',vmin=0,vmax=100,aspect='auto')
        ax.set(xticks=range(8),xticklabels=AXES,yticks=range(4),yticklabels=['0–<2 Hz','2–<6 Hz','6–<11 Hz','11–24.5 Hz'],title=m)
        for y in range(4):
            for x in range(8):
                v=pct.iloc[y,x]
                ax.text(x,y,f'{v:.0f}',ha='center',va='center',fontsize=8,color='white' if v>52 else 'black')
    fig.colorbar(im,ax=axes,label='Fraction of axis error energy (%)',shrink=.8)
    fig.savefig(OUT/'axis_bands.png',dpi=180)
    plt.close(fig)


def supplements():
    d=pd.read_csv(OUT/'supplement_summary.csv').query("horizon=='wave'")
    fig,axes=plt.subplots(1,2,figsize=(9.3,3.8),layout='constrained')
    for ax,metric,label in zip(axes,['v_vec','w_vec'],['Velocity RMSE (m/s)','Body-rate RMSE (rad/s)']):
        for j,(name,color) in enumerate(COLORS.items()):
            values=d.query('model==@name').pivot(index='step',columns='seed',values=metric)
            x=np.array([0,1])+.035*(j-1.5)
            for seed in values:
                ax.plot(x,values[seed],color=color,alpha=.38,lw=.8,marker='.')
            ax.plot(x,values.mean(1),color=color,lw=2,marker='o',label=name.replace('_',' '))
        ax.set(xticks=[0,1],xticklabels=['1,600','3,200'],xlabel='Gradient updates',ylabel=label)
        ax.grid(alpha=.16)
    axes[1].legend(frameon=False,fontsize=8)
    fig.savefig(OUT/'seeds_budget.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    frozen()
    if (OUT/'supplement_summary.csv').exists():
        supplements()
