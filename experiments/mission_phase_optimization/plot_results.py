"""Figures use paired checkpoint means. No checkpoint is selected in this script."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dynamics import AXES, MODELS, RESULT

COLORS=dict(zip(MODELS,['#087d83','#a92b48','#a66a11','#617285','#77529e','#287331','#515660','#cc4f08']))
LABELS=['Roll','Pitch','Forward velocity','Right velocity','Down velocity','p','q','r']
UNITS=['rad','rad','m/s','m/s','m/s','rad/s','rad/s','rad/s']


def lines(ax,data,key):
    for model in MODELS:
        arm=data[data.model==model].sort_values('step')
        ax.plot(arm.step,arm[key],marker='.',lw=1.4,color=COLORS[model],label=model)
    ax.set_xticks([400,1600,3200])
    ax.grid(alpha=.17)


def main():
    plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False})
    metrics=pd.read_csv(RESULT/'summary.csv')
    loss=pd.read_csv(RESULT/'fixed_split_losses.csv')
    wave=metrics.query("horizon=='wave'")
    for data,stem,unit in [(wave,'validation_axes',False),
                           (loss.query("split=='train'").groupby(['model','step'],as_index=False)[AXES].mean(),
                            'train_axes',True)]:
        fig,axes=plt.subplots(2,4,figsize=(13,5.8),layout='constrained')
        for ax,key,label,u in zip(axes.flat,AXES,LABELS,UNITS):
            lines(ax,data,key)
            ax.set(title=label,xlabel='Optimizer steps',ylabel='Standardized train MSE' if unit else 'RMSE ('+u+')')
        axes[0,0].legend(fontsize=7,ncol=2)
        fig.savefig(RESULT/(stem+'.png'),dpi=155);plt.close(fig)
    fig,axes=plt.subplots(3,4,figsize=(13,8.1),layout='constrained')
    for row,key,label in zip(axes,['v_vec','w_vec','position_vec'],['Velocity (m/s)','Angular rate (rad/s)','Position (m)']):
        for ax,h in zip(row,['wave','200ms','500ms','1s']):
            lines(ax,metrics[metrics.horizon==h],key)
            ax.set(title=label+' · '+h,xlabel='Optimizer steps',ylabel='RMSE')
    axes[0,0].legend(fontsize=7,ncol=2)
    fig.savefig(RESULT/'vector_curves.png',dpi=150);plt.close(fig)

    pareto=pd.read_csv(RESULT/'pareto.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for ax,zoom in zip(axes,[False,True]):
        for model in MODELS:
            arm=pareto[pareto.model==model].sort_values('step')
            ax.plot(arm.v_vec,arm.w_vec,'.-',lw=1,alpha=.8,label=model,color=COLORS[model])
            end=arm.iloc[-1]
            ax.scatter(end.v_vec,end.w_vec,marker='s',s=27,color=COLORS[model])
            if zoom and model in ('M6','M6vel2'):
                for _,r in arm.iterrows():
                    if r.step in (1600,3200):
                        ax.annotate(str(r.step),(r.v_vec,r.w_vec),xytext=(2,4),
                                    textcoords='offset points',fontsize=7,color=COLORS[model])
        front=pareto[pareto.pareto_all].sort_values('v_vec')
        ax.scatter(front.v_vec,front.w_vec,facecolors='none',edgecolors='black',s=54,lw=.8)
        ax.set(xlabel='Full-horizon velocity RMSE (m/s)',ylabel='Angular rate RMSE (rad/s)',
               title='All checkpoints' if not zoom else 'Detail near the low-error boundary')
        if zoom:
            ax.set_xlim(pareto.v_vec.min()-.004,.43);ax.set_ylim(pareto.w_vec.min()-.002,.647)
    axes[0].legend(fontsize=8)
    fig.suptitle('Circles mark nondominated checkpoints; squares mark 3,200 steps')
    fig.savefig(RESULT/'pareto.png',dpi=165);plt.close(fig)

    bands=pd.read_csv(RESULT/'p_bands.csv').groupby('model').mean(numeric_only=True).loc[['M0','M5','M6']]
    regimes=pd.read_csv(RESULT/'p_regimes.csv').query("model=='M5'").groupby('regime').mean(numeric_only=True)
    harmonics=pd.read_csv(RESULT/'p_harmonics.csv',dtype={'harmonics':str}).query("model=='M5'")
    harmonic=harmonics.groupby(['harmonics','source'])[['base_mse','post_mse']].mean()
    fit=(100*(1-harmonic.post_mse/harmonic.base_mse)).unstack().loc[['1','2','3','4','12','34','1234']]
    fig,(axes1,axes2,axes3)=plt.subplots(1,3,figsize=(12,4.3),layout='constrained')
    bands[['slow','fund_band','second_band','high']].set_axis(['<2','2–6','6–11','≥11'],axis=1).plot.bar(
        stacked=True,ax=axes1,color=['#ddd8ce','#aabcb4','#448e87','#345b77'],rot=0)
    axes1.set(xlabel='',ylabel='p MSE (rad²/s²)',title='Roll-rate error by frequency')
    axes1.legend(title='Hz',fontsize=7)
    regimes.loc[['ordinary','large_nonspike','spike'],['point_share','error_energy_share']].mul(100).set_axis(
        ['Samples','Error energy'],axis=1).plot.bar(ax=axes2,rot=12,color=['#aabcb4','#345b77'])
    axes2.set(xlabel='',ylabel='Share (%)',title='M5 motion regimes')
    fit.plot.bar(ax=axes3,color=['#a66a11','#087d83'],rot=0)
    axes3.axhline(0,color='0.4',lw=.7)
    axes3.set(xlabel='Harmonics in the fitted head',ylabel='Validation p MSE reduction (%)',title='M5 train-fitted harmonic heads')
    fig.savefig(RESULT/'roll_rate.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    main()
