"""Render compact development comparisons from the published tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parent/'results'
channels=['motor','common','diff','rudder']
axes=['vD','q','p','r']
unit=['m/s','rad/s','rad/s','rad/s']
colors=['#156486','#c65524','#548037']
def read(name):
    return pd.read_csv(R/(name+'.csv'))
def save(fig,name):
    fig.savefig(R/(name+'.png'),dpi=150,bbox_inches='tight')
    plt.close(fig)

def main():
    gains=read('gains')
    fig,axs=plt.subplots(2,2,figsize=(9,6),layout='constrained')
    for panel,c,a,u in zip(axs.flat,channels,axes,unit):
        for name,group in gains[gains.channel==c].groupby('id'):
            arch,_,seed,_=name.split('_')
            panel.plot(group.ms,group[a],color=colors[['gru','tcn','transformer'].index(arch)],ls={'17':'-','29':'--','43':':'}[seed])
        panel.axhline(0,color='0.6',lw=.7);panel.set(title=f'{c} → {a}',xlabel='Lead (ms)',ylabel=f'{u} / command')
    fig.legend([Line2D([],[],color=k) for k in colors]+[Line2D([],[],color='0.2',ls=k) for k in ['-','--',':']],['GRU','TCN','Transformer','17','29','43'],loc='lower center',bbox_to_anchor=(.5,-.07),ncol=6)
    save(fig,'gain_curves')
    match=read('observational_contrasts')
    fig,axs=plt.subplots(1,4,figsize=(12,3.2),layout='constrained')
    for panel,c,a,u in zip(axs,channels,axes,unit):
        v=match.query('channel==@c').groupby(['ms','i','j']).mean(numeric_only=True).reset_index()
        for ms,sub in v.groupby('ms'):
            panel.scatter(sub['observed_'+a],sub[a],s=24,label=f'{ms} ms',alpha=.75)
        panel.axline((0,0),slope=1,color='0.6',lw=1)
        panel.set(title=c,xlabel=f'Logged Δ{a} contrast ({u})',ylabel=f'Model Δ{a} contrast ({u})',aspect='equal')
    axs[0].legend(fontsize=8)
    save(fig,'matched_flights')
    uq=read('disagreement').query("group=='all'")
    fig,axs=plt.subplots(1,2,figsize=(8,3),layout='constrained')
    for panel,(ms,sub) in zip(axs,uq.groupby('ms')):
        for c,g in sub.groupby('channel'):
            panel.scatter(g.state_sd,g.response_sd,label=c,s=13,alpha=.7)
        panel.set(title=f'{ms} ms · flight means',xlabel='Normalized state SD',ylabel='Normalized paired-response SD')
    axs[-1].legend(fontsize=7)
    save(fig,'disagreement')
    b=read('rollout')
    c=read('mission_rollout')
    fig,axs=plt.subplots(1,3,figsize=(11,3.2),layout='constrained')
    for arch,df in b.groupby(b.id.str.split('_').str[0]):
        val=df.groupby('ms').mean(numeric_only=True)
        axs[0].plot(val.index[:6],val.vD.iloc[:6],'.-',label=arch)
        axs[1].plot(val.index,val.outside_joint_state*100,'.-',label=arch)
    axs[0].plot(val.index[:6],val.hold_vD.iloc[:6],'k:',label='hold')
    for name,g in c.groupby('model'):
        val=g.groupby('ms').vx.mean();axs[2].plot(val.index,val,'.-',label=name)
    for ax,title,ylabel in zip(axs,['B · recorded commands','B · state support','C · Mission, forward velocity'],['vD RMSE (m/s)','Outside joint state support (%)','Forward RMSE (m/s)']):
        ax.set(title=title,xlabel='Lead (ms)',ylabel=ylabel);ax.legend(fontsize=7)
    save(fig,'autonomous')
if __name__=='__main__': main()
