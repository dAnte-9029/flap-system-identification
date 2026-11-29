import json
import numpy as np
import pandas as pd
import torch
from dynamics import Forecast, AXES, CFG, MODELS, RESULT, STEPS, VECTOR, V6, path, prior, restore
from eval_phase import timing

METRICS=AXES+VECTOR
KEYS=['model','seed','step']
SCENARIOS=(('speed_under_rate','w_vec','v_vec'),('rate_under_speed','v_vec','w_vec'))


def collect(stem,keys,count):
    files=list((RESULT/'parts').glob(stem+'_*.csv'))
    frame=pd.concat([pd.read_csv(f) for f in sorted(files)],ignore_index=True)
    assert len(frame)==count and not frame.duplicated(keys).any(),(stem,len(frame),count)
    assert set(frame.model)==set(MODELS)
    frame.sort_values(keys,inplace=True)
    frame.to_csv(RESULT/(stem+('.csv.gz' if stem=='time_grid' else '.csv')),index=False)
    return frame


def lofo(wave,reference):
    choices=[]
    held=[]
    for model,arm in wave.groupby('model'):
        for flight in sorted(arm.flight.unique()):
            other=arm[arm.flight!=flight]
            avg=other.groupby('step')[METRICS].mean()
            ref_train=reference[reference.flight!=flight]
            ref_hold=reference[reference.flight==flight]
            assert len(other)==3*3*len(STEPS) and len(ref_train)==9 and len(ref_hold)==3
            for rule,constraint,goal in SCENARIOS:
                limit=ref_train[constraint].mean()
                options=avg[avg[constraint]<=limit+1e-7].sort_values([goal,'step'])
                pick=dict(model=model,held_flight=flight,rule=rule,constraint=constraint,objective=goal,
                          selection_constraint_limit=limit,feasible_candidates=len(options))
                if len(options):
                    step=int(options.index[0])
                    pick.update(chosen_step=step,selection_constraint=avg.loc[step,constraint],
                                selection_objective=avg.loc[step,goal])
                    actual=arm[(arm.flight==flight)&(arm.step==step)]
                    comp=actual.merge(ref_hold[['seed',*METRICS]],on='seed',validate='one_to_one',suffixes=('','_ref'))
                    pick['held_constraint_met']=bool(comp[constraint].mean()<=ref_hold[constraint].mean()+1e-7)
                    for _,r in comp.iterrows():
                        held.append(dict(model=model,held_flight=flight,rule=rule,step=step,seed=r.seed,
                                    **{k:r[k] for k in METRICS},**{k+'_minus_ref':r[k]-r[k+'_ref'] for k in METRICS}))
                choices.append(pick)
    return pd.DataFrame(choices),pd.DataFrame(held)


def pareto(frame):
    arr=frame[['v_vec','w_vec']].to_numpy()
    return [not np.any(np.all(arr<=p,axis=1)&np.any(arr<p,axis=1)) for p in arr]


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    total=len(MODELS)*len(STEPS)*len(CFG['seeds'])
    perf=collect('per_flight',KEYS+['flight','horizon'],total*4*4)
    grid=collect('time_grid',KEYS+['flight','k'],total*4*50)
    train=collect('full_train',KEYS+['flight'],total*5)
    check=collect('checkpoint',KEYS,total)
    vals=perf[METRICS].to_numpy()
    assert np.isfinite(vals).all() and (vals>=0).all()
    end=perf[perf.horizon!='wave'].copy()
    end['k']=end.horizon.map({'200ms':10,'500ms':25,'1s':50})
    paired=end.merge(grid,on=KEYS+['flight','k'],suffixes=('','_grid'),validate='one_to_one')
    for key in METRICS:
        np.testing.assert_allclose(paired[key],paired[key+'_grid'],atol=2e-6,rtol=3e-6)
    hist=pd.read_csv(V6/'results/per_flight.csv')
    match=perf.merge(hist,on=KEYS+['flight','horizon'],validate='one_to_one',suffixes=('','_v6'))
    assert len(match)==2*3*2*4*4
    delta=max(abs(match[k]-match[k+'_v6']).max() for k in METRICS)
    assert delta<2e-6
    assert check.v6_max_weight_diff.count()==12
    max_weight=check.v6_max_weight_diff.max()
    assert max_weight==0
    summary=perf.groupby(['model','step','horizon'])[METRICS].mean().reset_index()
    summary.to_csv(RESULT/'summary.csv',index=False)
    perf.groupby(KEYS+['horizon'])[METRICS].mean().to_csv(RESULT/'per_seed.csv')
    wave=perf.query("horizon=='wave'").copy()
    combined=pd.concat([perf,hist.query("model=='M2'")],ignore_index=True)
    paired_arms=[]
    for a,b in [('M2','M7'),('M7','M5'),('M5','M6'),('M6','M6vel2'),('M5','M6vel2'),
                ('GRU','GRUphase'),('M5','GRUphase'),('M6','GRUphase'),('M6vel2','GRUphase'),('M5','AngLinear'),('M5','AngTanh'),('AngLinear','AngTanh'),('M6','AngTanh')]:
        key=['seed','step','flight','horizon']
        one=combined[combined.model==a].set_index(key)[METRICS]
        two=combined[combined.model==b].set_index(key)[METRICS]
        support=one.index.intersection(two.index)
        paired_arms.append((two.loc[support]-one.loc[support]).reset_index().assign(reference=a,model=b))
    pd.concat(paired_arms,ignore_index=True).to_csv(RESULT/'paired.csv',index=False)
    ref=hist.query("model=='M5' and step==3200 and horizon=='wave'")
    choices,held=lofo(wave,ref)
    choices.to_csv(RESULT/'lofo_choices.csv',index=False)
    held.to_csv(RESULT/'lofo_held.csv',index=False)
    front=summary.query("horizon=='wave'").copy()
    front['pareto_all']=pareto(front)
    front['pareto_within_model']=False
    for _,arm in front.groupby('model'):
        front.loc[arm.index,'pareto_within_model']=pareto(arm)
    front.to_csv(RESULT/'pareto.csv',index=False)
    (tr,val),stats=prior.load_split('cpu')
    trainval=[]
    for split,table in [('train',train),('validation',wave)]:
        for keys,g in table.groupby(KEYS):
            axis=g[AXES].to_numpy()
            if split=='validation':
                axis=(axis/stats[1].numpy())**2
            means=np.average(axis,axis=0,weights=g.n)
            v_physical=np.sqrt((means[2:5]*stats[1].numpy()[2:5]**2).sum())
            w_physical=np.sqrt((means[5:8]*stats[1].numpy()[5:8]**2).sum())
            trainval.append(dict(zip(KEYS,keys),split=split,**dict(zip(AXES,means)),mean_nmse=means.mean(),
                                 velocity_pooled_rmse=v_physical,angular_pooled_rmse=w_physical))
    pd.DataFrame(trainval).to_csv(RESULT/'fixed_split_losses.csv',index=False)
    timings=[]
    for model in MODELS:
        for seed in CFG['seeds']:
            net,ck=restore(model,seed,3200,stats)
            timings.append(dict(model=model,seed=seed,network_parameters=sum(p.numel() for p in net.parameters()),
                           seconds=ck['seconds'],**timing(Forecast(model,net,stats),val)))
    pd.DataFrame(timings).to_csv(RESULT/'cost.csv',index=False)
    for model in MODELS:
        for seed in CFG['seeds']:
            log=pd.read_csv(RESULT/'training'/f'{model}_{seed}.csv')
            assert list(log.step)==list(STEPS)
            assert np.isfinite(log.to_numpy()).all() and (np.diff(log.seconds)>0).all()
            for n in STEPS:
                ck=torch.load(path(model,seed,n),weights_only=True,map_location='cpu')
                assert len(ck['optimizer']['state'])==len(ck['network'])
                assert all(s['step'].item()==n for s in ck['optimizer']['state'].values())
                assert all(len(ck[k])>0 for k in ('sampler_rng','cpu_rng','cuda_rng'))
                np.testing.assert_allclose(log.loc[log.step==n,AXES],[[ck['log'][-1][k] for k in AXES]])
    verification=dict(checkpoints=total,common_windows=1521,training_windows=1076,
                      matched_v6_metric_rows=len(match),v6_metric_max_difference=delta,
                      v6_weight_max_difference=max_weight,grid_metric_rows=len(grid),held_out_rules=len(choices))
    (RESULT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')


if __name__=='__main__':
    main()
