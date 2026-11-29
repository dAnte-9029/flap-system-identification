from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent
R=BASE/'results'
PREV=BASE.parent/'mission_koopman_round2/results'


def main():
    q=pd.read_csv(R/'q_metrics.csv')
    keys=['seed','step','flight']
    prior=pd.read_csv(PREV/'supplement_per_flight.csv').query("model=='koopman' and horizon=='wave'").set_index(keys).sort_index()
    baseline=q[q.case=='A'].set_index(keys).sort_index()
    assert prior.index.equals(baseline.index)
    print("float32 archived vs float64 waveform RMSE max", abs(prior.q-baseline.rmse).max())
    np.testing.assert_allclose(prior.q,baseline.rmse,atol=2e-6)
    bands=pd.read_csv(PREV/'supplement_bands.csv').query("model=='koopman' and band=='second_band'").set_index(keys).sort_index()
    np.testing.assert_allclose(bands.q,baseline.band_mse,atol=3e-7)
    seed=q.groupby(['step','case','seed']).mean(numeric_only=True)
    seed.to_csv(R/'q_seed_means.csv')
    print(seed.groupby(['step','case'])[['rmse','band_mse','rmse_10','rmse_25','rmse_50']].mean().round(5))
    print(seed.loc[3200][['rmse','band_mse']].round(5))
    print(pd.read_csv(R/'origin_frequency.csv').groupby('step').mean(numeric_only=True))
    pairs=[]
    for step,subset in q.groupby('step'):
        for metric in ('rmse','band_mse','rmse_10','rmse_25','rmse_50'):
            result=subset.pivot(index=['seed','flight'],columns='case',values=metric)
            for a,b in [('A','B'),('B','C'),('C','D'),('A','D')]:
                diff=result[a]-result[b]
                pairs.append(dict(step=step,metric=metric,contrast=a+'-'+b,reduction=diff.mean(),
                                  improved_seed_flights=(diff>0).sum(),improved_seeds=(diff.groupby('seed').mean()>0).sum()))
    pd.DataFrame(pairs).to_csv(R/'paired.csv',index=False)
    probes=pd.read_csv(R/'phase_probes.csv')
    ref=pd.read_csv(PREV/'phase_transport.csv').query("model=='koopman'").copy()
    ref['k']=(ref.time/.02).round().astype(int)
    ref['drive']=ref.drive.replace({'all_hold':'hold'})
    idx=['k','drive','flight','harmonic']
    new=probes.query("step==1600 and seed==17 and method=='fixed'")
    np.testing.assert_allclose(new.set_index(idx).sort_index().r2,ref.set_index(idx).sort_index().r2,atol=1e-4)
    prof=probes.query('step==3200 and k in [10,25,50]').groupby(['drive','harmonic','method','k']).r2.mean().unstack()
    print(prof.round(3))
    new=pd.read_csv(R/'ablation_steps.csv.gz')
    new=new.query("sign==1 and k in [10,25,50]").copy()
    new['response']=np.select([new.channel=='roll_sp',new.channel=='pitch_sp'],[new.roll,new.pitch],new.vD)
    new['time']=new.k*.02
    old=pd.read_csv(PREV/'supplement_steps.csv')
    steps=pd.concat([old,new[old.columns]],ignore_index=True)
    steps['display_response']=steps.response*np.where(steps.channel=='thrust',1.,180/np.pi)
    stepseed=steps.groupby(['model','step','channel','time','seed']).display_response.mean()
    stepseed.to_csv(R/'all_step_seed_means.csv')
    print(stepseed.xs((3200,1.),level=('step','time')).unstack().round(3))
    print(stepseed.xs((1600,1.),level=('step','time')).unstack().round(3))
    fig,axs=plt.subplots(1,3,figsize=(11,3.5),layout='constrained')
    for ax,key,unit in zip(axs[:2],['rmse','band_mse'],['Waveform RMSE (rad/s)','6–11 Hz MSE (rad²/s²)']):
        table=seed.loc[3200][key].unstack()
        for s in table: ax.plot(table.index,table[s],'.-',alpha=.42)
        ax.plot(table.index,table.mean(1),'o-',color='#1d4773')
        ax.set(xlabel='Phase correction',ylabel=unit);ax.grid(alpha=.16)
    v=stepseed.xs((3200,'pitch_sp',1.),level=('step','channel','time')).unstack().loc[['no_hidden','no_consistency','koopman','nonlinear']]
    for s in v: axs[2].scatter(range(len(v)),v[s],label=str(s))
    axs[2].axhline(0,color='.45',lw=.8)
    axs[2].set(xticks=list(range(4)),xticklabels=['physical','no loss','Koopman','nonlinear'],ylabel='1 s pitch response (deg)')
    axs[2].legend(fontsize=8,title='Seed');axs[2].grid(alpha=.16)
    fig.savefig(R/'comparison.png',dpi=180)
    print('A wave and band, fixed phase readout verified against round 2')


if __name__=='__main__':main()
