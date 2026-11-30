"""Aggregate on flights first; retain date, task and seed pairing."""
from catalog import HERE,RESULT,SETTINGS,SEEDS
from support import *
import json
from scipy.stats import spearmanr

MEAS=AXES+['vN','vE','v_horizontal','v_vec','w_vec','position_vec','position_vs_integrated_velocity']
PAIR=['domain','date','flight']
SCORES=['v_frame_x','v_frame_y','v_horizontal','vD','p','q','v_vec','w_vec','position_vec']


def weighted(df,keys,cols,square=False):
    a=df[keys].copy()
    a['n']=df.n.to_numpy()
    a[cols]=df[cols].pow(2 if square else 1).mul(df.n,axis=0)
    b=a.groupby(keys,sort=False).sum()
    b[cols]=b[cols].div(b.n,axis=0)
    if square:b[cols]=np.sqrt(b[cols].clip(lower=0))
    return b.reset_index()


def stage(name,parts=('g0','transfer')):
    return pd.concat([pd.read_csv(RESULT/p/(name+'.csv.gz')) for p in parts],ignore_index=True)


def verify_g0():
    g=stage('metrics',['g0'])
    keys=['model','seed','flight','horizon']
    m=weighted(g[g.model.isin(SETTINGS)],keys,MEAS,True).set_index(keys).sort_index()
    prev=pd.read_csv(HERE.parent/'mission_objective/results/per_flight.csv.gz')
    prev=pd.concat([prev[(prev.model==name)&(prev.loss==lo)&(prev.schedule==sc)&(prev.step==3200)] for name,(lo,sc) in SETTINGS.items()]).set_index(keys).sort_index()
    assert m.index.equals(prev.index) and np.array_equal(m.n,prev.n)
    cols=[c for c in MEAS if c in prev]
    diff=(m[cols]-prev[cols]).abs()
    diff.to_csv(RESULT/'g0_absolute_differences.csv.gz')
    peak=diff.max().max()
    assert peak<5e-5, (peak,diff.max())
    print('G0 rows',len(m),'max absolute difference',peak,flush=True)


def summaries(df,tail,cols,rms=False,name='metrics'):
    flight=weighted(df,PAIR+tail,cols,rms)
    flight.to_csv(RESULT/(name+'_flight.csv.gz'),index=False)
    daily=flight.groupby(['domain','date']+tail,as_index=False)[cols].mean()
    daily.to_csv(RESULT/(name+'_date.csv.gz'),index=False)
    summaries=[]
    for label,tab in [('flight_equal',flight),('date_equal',daily)]:
        summaries.append(tab.groupby(['domain']+tail,as_index=False)[cols].mean().assign(weighting=label))
    agg=pd.concat(summaries,ignore_index=True)
    agg.to_csv(RESULT/(name+'_overall_seed.csv.gz'),index=False)
    return flight,daily,agg


def pairing(flight,daily):
    rows=[]
    for unit,data in [('flight',flight),('date',daily)]:
        idx=['domain','date']+(['flight'] if unit=='flight' else [])+['seed','horizon']
        phase=data[data.model=='Transformerphase'].set_index(idx)[SCORES]
        plain=data[data.model=='Transformer'].set_index(idx)[SCORES]
        dif=(plain-phase).reset_index()
        dif.to_csv(RESULT/f'phase_gain_{unit}.csv.gz',index=False)
        avg=dif.groupby([k for k in idx if k!='seed'],as_index=False)[SCORES].mean()
        rng=np.random.default_rng(4209)
        for (domain,hor),g in avg.groupby(['domain','horizon']):
            for c in SCORES:
                x=g[c].to_numpy()
                lo=hi=np.nan
                if unit=='date' and len(x)>=5:
                    lo,hi=np.quantile(rng.choice(x,(5000,len(x)),replace=True).mean(1),[.025,.975])
                rows.append(dict(domain=domain,horizon=hor,unit=unit,metric=c,n=len(x),improved=(x>0).sum(),
                    mean_gain=x.mean(),min_gain=x.min(),max_gain=x.max(),paired_lo=lo,paired_hi=hi))
    pd.DataFrame(rows).to_csv(RESULT/'paired_summary.csv',index=False)


def diagnostics():
    win=stage('windows_diagnostics')
    train=win[win.domain=='TRAIN'][FEATURES]
    lim=train.quantile([.05,.95]).T
    lim.columns=['low','high']
    lim.to_csv(RESULT/'training_ranges.csv')
    for c in FEATURES:
        win[c+'_outside']=(win[c]<lim.loc[c,'low'])|(win[c]>lim.loc[c,'high'])
    measures=FEATURES+[x+'_outside' for x in FEATURES]+['true_velocity_position_wave','true_velocity_position_1s']
    wd=win.copy()
    for col in ['true_velocity_position_wave','true_velocity_position_1s']:wd[col]=wd[col]**2
    flight=wd.groupby(PAIR)[measures].mean()
    for col in ['true_velocity_position_wave','true_velocity_position_1s']:flight[col]=np.sqrt(flight[col])
    flight.to_csv(RESULT/'distribution_flight.csv.gz')
    flight.groupby(['domain','date']).mean().to_csv(RESULT/'distribution_date.csv')
    for metric in ['vD','q']:
        for m in ('Transformer','Transformerphase','PhaseOracle'):
            win[m+'_'+metric]=win[[f'{m}_{metric}_{seed}' for seed in SEEDS]].mean(1)
        win['gain_'+metric]=win['Transformer_'+metric]-win['Transformerphase_'+metric]
    test=win[win.domain!='TRAIN']
    cols=['clock_rmse','phase1_mae_deg','phase2_mae_deg','gain_vD','gain_q','Transformerphase_vD','Transformerphase_q','PhaseOracle_vD','PhaseOracle_q']
    rows=[]
    for keys,g in test.groupby(PAIR):
        for variable in ['clock_rmse','phase1_mae_deg','phase2_mae_deg','speed','roll_ref_range','thrust_range','spike_rate','gyro_age_ms','p_high_energy']:
            for c in cols[3:7]:
                rho=spearmanr(g[variable],g[c]).statistic if g[variable].nunique()>1 and g[c].nunique()>1 else np.nan
                rows.append(dict(zip(PAIR,keys),feature=variable,target=c,windows=len(g),spearman=rho))
    pd.DataFrame(rows).to_csv(RESULT/'associations_flight.csv.gz',index=False)
    # Descriptive strata fixed by training percentiles of state or command variables.
    rows=[]
    for variable in ['speed','frequency','roll_ref_range','pitch_ref_range','thrust_range','gyro_age_ms','spike_rate','p_high_energy']:
        for (domain,date,flight,outside),g in test.groupby(PAIR+[variable+'_outside']):
            rows.append(dict(domain=domain,date=date,flight=flight,feature=variable,outside=outside,n=len(g),**g[cols].mean().to_dict()))
    pd.DataFrame(rows).to_csv(RESULT/'window_strata.csv.gz',index=False)


def main():
    verify_g0()
    m=stage('metrics')
    m.to_csv(RESULT/'metrics_task_flight.csv.gz',index=False)
    per,day,agg=summaries(m,['model','seed','horizon'],MEAS,True)
    pairing(per,day)
    b=stage('bands')
    b.to_csv(RESULT/'bands_task_flight.csv.gz',index=False)
    summaries(b,['model','seed','band'],['vD','p','q'],name='bands')
    clock=stage('clock')
    # Mean absolute angles are linear. Pool squared frequency errors before taking roots.
    fc=weighted(clock,PAIR+['clock','step'],['freq_rmse','mean_freq_rmse'],True)
    angles=weighted(clock,PAIR+['clock','step'],['phase1_deg','phase2_deg'])
    keys=PAIR+['clock','step','n']
    fc=fc.merge(angles,on=keys,validate='one_to_one')
    fc.to_csv(RESULT/'clock_flight.csv.gz',index=False)
    fc.groupby(['domain','date','clock','step'])[['freq_rmse','mean_freq_rmse','phase1_deg','phase2_deg']].mean().to_csv(RESULT/'clock_date.csv.gz')
    # Single flight whole-wave pointwise RMSE, then date and flight equal reporting.
    cr=[]
    for key,g in fc.groupby(PAIR+['clock']):
        cr.append(dict(zip(PAIR+['clock'],key),freq_rmse=rms_series(g.freq_rmse),mean_freq_rmse=g.mean_freq_rmse.iloc[0],
                       phase1_deg=g.phase1_deg.mean(),phase2_deg=g.phase2_deg.mean(),phase2_end=g.iloc[-1].phase2_deg))
    pd.DataFrame(cr).to_csv(RESULT/'clock_wave_flight.csv.gz',index=False)
    overall=agg.groupby(['domain','weighting','model','horizon'],as_index=False)[MEAS].mean()
    overall.to_csv(RESULT/'summary.csv',index=False)
    ranked=day[(day.horizon=='wave')&day.model.isin(SETTINGS)].groupby(['domain','date','model'],as_index=False)[MEAS].mean()
    for axis in ['v_horizontal','v_vec','w_vec','position_vec']:
        ranked[axis+'_rank']=ranked.groupby(['domain','date'])[axis].rank(method='min')
    pareto=[]
    for _,g in ranked.groupby(['domain','date']):
        xy=g[['v_vec','w_vec']].to_numpy()
        pareto.extend([dict(domain=r.domain,date=r.date,model=r.model,nondominated=not (((xy<=xy[i]).all(1))&((xy<xy[i]).any(1))).any())
                       for i,r in enumerate(g.itertuples())])
    ranked.merge(pd.DataFrame(pareto)).to_csv(RESULT/'date_ranks.csv',index=False)
    stage('waveforms').to_csv(RESULT/'waveforms.csv.gz',index=False)
    diagnostics()


def rms_series(x):
    return np.sqrt(np.mean(x**2))


if __name__=='__main__':main()
