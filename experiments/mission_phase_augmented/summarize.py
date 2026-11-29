"""Consolidate complete paired tables, cross-check archives and draw study figures."""
import json
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models import weight_path, COLUMNS
from metrics_appendix import main as write_appendix
from eval_phase import AXES, VECTOR, MODELS, CFG, HERE, RESULT

METRICS = AXES+VECTOR
PAIRS = [('M0','M1'),('M0','M2'),('M1','M2'),('M0','M3'),('M0','M4'),('M0','M5'),
         ('M2','M5'),('M3','M5'),('M4','M5'),('M5','M6'),('M2','M6')]
LABELS = ['Roll','Pitch','Forward','Right','vD','p','q','r']
COLORS = dict(zip(MODELS,['#555960','#84959b','#d88312','#7393bd','#9576aa','#007984','#a72849']))


def collect(name, keys, count):
    files = sorted((RESULT/'parts').glob(name+'_*.csv'))
    table = pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    assert len(table)==count and not table.duplicated(keys).any(),(name,len(table),count)
    assert set(table.model)==set(MODELS)
    table.sort_values(keys,inplace=True)
    table.to_csv(RESULT/(name+'.csv'),index=False)
    return table


def match(current,old,keys,columns):
    merged = current.merge(old,on=keys,validate='one_to_one',suffixes=('','_old'))
    assert len(merged)==len(current)==len(old)
    max_error = 0.
    for a,b in columns:
        prior = merged[b+'_old'] if b in current.columns else merged[b]
        actual = merged[a]
        np.testing.assert_allclose(actual,prior,rtol=0,atol=3e-6)
        max_error=max(max_error,abs(actual-prior).max())
    return max_error


def figures(summary,waves):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    arm=summary.query("step==3200 and horizon=='wave'").set_index('model').loc[MODELS]
    fig,(left,right)=plt.subplots(1,2,figsize=(11,4.2),width_ratios=(1.75,1),layout='constrained')
    pct=100*(arm[METRICS]/arm.loc['M0',METRICS].astype(float)-1)
    lim=max(abs(pct.to_numpy()).max(),1)
    im=left.imshow(pct.to_numpy(dtype=float),cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
    for i,mid in enumerate(MODELS):
        for j,col in enumerate(METRICS):
            left.text(j,i,f'{pct.loc[mid,col]:+.0f}',ha='center',va='center',fontsize=7,
                      color='white' if abs(pct.loc[mid,col])>.62*lim else 'black')
    left.set_xticks(range(len(METRICS)),LABELS+['|v|','|ω|','Pos'],rotation=40,ha='right')
    left.set_yticks(range(7),MODELS);left.set_title('Full-horizon RMSE change from M0 (%)')
    fig.colorbar(im,ax=left,shrink=.7)
    for mid in MODELS:
        d=summary.query("step==3200 and model==@mid").set_index('horizon')
        right.plot([.2,.5,1.],d.loc[['200ms','500ms','1s'],'q'],color=COLORS[mid],marker='.',label=mid)
    right.set(xlabel='Horizon (s)',ylabel='q RMSE (rad/s)',title='Pitch-rate endpoints')
    right.legend(ncol=2,fontsize=8)
    fig.savefig(RESULT/'comparison.png',dpi=170);plt.close(fig)
    for axis in ['vD','q']:
        fig,axes=plt.subplots(2,2,figsize=(11,5.8),sharex=True,layout='constrained')
        for ax,(flight,g) in zip(axes.flat,waves.groupby('flight')):
            obs=g.query("model=='M0'")
            ax.plot(obs.time_s,obs['truth_'+axis],color='black',label='Measured',lw=2.2)
            for mid in MODELS:
                d=g[g.model==mid]
                ax.plot(d.time_s,d[axis],color=COLORS[mid],label=mid,lw=1.1,
                        linestyle='--' if mid in ('M1','M3','M4') else '-')
            ax.set_title(flight.split('/')[-1].split('_2026')[0]+'  '+obs.window_id.iloc[0])
            ax.set(xlabel='Horizon (s)',ylabel=axis+(' (m/s)' if axis=='vD' else ' (rad/s)'))
        axes[0,0].legend(ncol=4,fontsize=7,loc='best')
        fig.savefig(RESULT/('wave_'+axis+'.png'),dpi=160);plt.close(fig)

    first = waves[waves.flight==sorted(waves.flight.unique())[0]]
    fig,axes = plt.subplots(2,4,figsize=(13,6),sharex=True,layout='constrained')
    truth = first.query("model=='M0'")
    units = ['rad','rad','m/s','m/s','m/s','rad/s','rad/s','rad/s']
    for ax,key,label,unit in zip(axes.flat,AXES,LABELS,units):
        ax.plot(truth.time_s,truth['truth_'+key],color='black',lw=2,label='Measured')
        for mid in ['M0','M2','M5','M6']:
            d = first[first.model==mid]
            ax.plot(d.time_s,d[key],color=COLORS[mid],lw=1.25,label=mid)
        ax.set(title=label,ylabel=unit,xlabel='Horizon (s)')
    axes[0,0].legend(fontsize=7,ncol=2)
    fig.suptitle('First validation flight, middle window: '+truth.window_id.iloc[0])
    fig.savefig(RESULT/'wave_eight_axes.png',dpi=155)
    plt.close(fig)


def check_training():
    checks = []
    for model in COLUMNS:
        for seed in CFG['seeds']:
            log = pd.read_csv(RESULT/'training'/f'{model}_{seed}.csv')
            assert log.step.tolist()==list(range(400,3201,400)) and np.isfinite(log.to_numpy()).all()
            assert (log.seconds.diff().dropna()>0).all()
            previous = None
            for step in CFG['checkpoints']:
                ck = torch.load(weight_path(model,seed,step),map_location='cpu',weights_only=True)
                assert (ck['kind'],ck['seed'],ck['steps'])==(model,seed,step)
                at_step = log[log.step==step].iloc[0]
                np.testing.assert_allclose(ck['curve'][-1][1:],at_step[['physical_mse','latent_mse']].to_numpy(float))
                np.testing.assert_allclose(ck['seconds'],at_step.seconds)
                params = ck['model']
                assert all(v.isfinite().all() for v in params.values())
                d = params['input.weight'][:,3:]
                assert d[:8].norm()>0 and d[8:].norm()>0
                if previous is not None:
                    assert all(not torch.equal(previous[k],v) for k,v in params.items())
                previous = params
                checks.append(dict(model=model,seed=seed,step=step,physical_D_norm=d[:8].norm().item(),
                                   hidden_D_norm=d[8:].norm().item(),seconds=ck['seconds']))
    pd.DataFrame(checks).to_csv(RESULT/'checkpoint_checks.csv',index=False)


def main():
    check_training()
    keys=['seed','step','model']
    metrics=collect('per_flight',keys+['flight','horizon'],7*3*2*4*4)
    bands=collect('bands',keys+['flight','band'],7*3*2*4*5)
    cost=collect('cost',keys,7*3*2)
    control=collect('control',keys+['flight','channel','time_s'],7*3*4*3*3)
    waves=collect('waves',keys+['flight','time_s'],7*4*50)
    assert np.isfinite(metrics[METRICS]).all().all() and (metrics[METRICS]>=0).all().all()
    assert set(metrics.seed)==set(CFG['seeds']) and set(metrics.step)==set(CFG['checkpoints'])
    key=['seed','step','flight','horizon']
    v2=pd.read_csv(HERE.parent/'mission_koopman_round2/results/supplement_per_flight.csv').query("model=='koopman'")
    m0_err=match(metrics.query("model=='M0'"),v2,key,[(k,k) for k in METRICS+['vN','vE']])
    old=pd.read_csv(HERE.parent/'mission_frequency_timing/results/q_metrics.csv').query("case=='pure_delay' and head=='frozen_v3'").copy()
    horizons={'q_rmse':'wave','q_10':'200ms','q_25':'500ms','q_50':'1s'}
    long=old.melt(id_vars=key[:-1],value_vars=list(horizons),var_name='horizon',value_name='old_q')
    long.horizon=long.horizon.map(horizons)
    m1_err=match(metrics.query("model=='M1'"),long,key,[('q','old_q')])
    match(bands.query("model=='M1' and band=='second_band'"),old,key[:-1],[('q','band_mse')])
    for k in ['roll','pitch','vD','p','r','v_vec','position_vec','v_frame_x','v_frame_y']:
        a=metrics.query("model=='M0'").set_index(key)[k].sort_index()
        b=metrics.query("model=='M1'").set_index(key)[k].sort_index()
        np.testing.assert_array_equal(a,b)
    summary=metrics.groupby(['model','step','horizon'])[METRICS+['vN','vE']].mean().reset_index()
    summary.to_csv(RESULT/'summary.csv',index=False)
    metrics.groupby(keys+['horizon'])[METRICS].mean().to_csv(RESULT/'per_seed.csv')
    bands.groupby(['model','step','band'])[['vD','q']].mean().to_csv(RESULT/'band_summary.csv')
    cost.groupby(['model','step']).mean(numeric_only=True).drop(columns='seed').to_csv(RESULT/'cost_summary.csv')
    paired=[]
    for base,challenger in PAIRS:
        x=metrics.query('model==@base').set_index(key)[METRICS]
        y=metrics.query('model==@challenger').set_index(key)[METRICS]
        paired.append((y-x).reset_index().assign(reference=base,model=challenger))
    pairs=pd.concat(paired,ignore_index=True)
    pairs.to_csv(RESULT/'paired.csv',index=False)
    (RESULT/'verification.json').write_text(json.dumps(dict(
        paired_metric_rows=len(metrics),band_rows=len(bands),step_response_rows=len(control),
        checkpoint_log_pairs=24,max_archive_error_M0=m0_err,max_archive_error_M1_q=m1_err,
        matched_M0_rows=len(v2),matched_M1_rows=len(long)),indent=2)+'\n')
    print('max archive differences M0/M1',m0_err,m1_err)
    figures(summary,waves)
    write_appendix()
    print(summary.query("step==3200 and horizon=='wave'").to_string(index=False))


if __name__=='__main__':
    main()
