"""Check count, support, finite logs, RNG pairing and unchanged pre-schedule prefixes."""
import json
import numpy as np
import pandas as pd
import torch
from engine import LOGS,MAIN,RESULTS,SEEDS,V7,WEIGHTS,identifier,v7
from check_resume import equal
from compare import KEY,ALLMETRICS


def main():
    data=pd.read_csv(RESULTS/'per_flight.csv.gz')
    assert len(data)==8*4*4*3*37 and not data.duplicated(KEY).any()
    assert np.isfinite(data[ALLMETRICS]).all().all()
    n_runs=0; files=0; updates=0; contiguous=0
    for path in LOGS.glob('*.csv'):
        f=pd.read_csv(path)
        m,l,s,seed=f.iloc[0][['model','loss','schedule','seed']]
        steps=f.step.to_list()
        paired=m in MAIN and l=='L0' and s!='S0'
        assert steps==list(range(2000 if paired else 400,3201,400))
        assert np.isfinite(f.select_dtypes('number')).all().all() and np.all(np.diff(f.seconds)>0)
        updates+=len(f)*400
        tag=identifier(m,l,s,seed)
        for step in steps:
            ck=torch.load(WEIGHTS/f'{tag}_{step}.pt',map_location='cpu',weights_only=True)
            assert ck['step']==step and all(v['step'].item()==step for v in ck['optimizer']['state'].values())
            if m in MAIN and l=='L2' and s=='S2' and step<=1600:
                other=torch.load(WEIGHTS/f'{identifier(m,l,"S0",seed)}_{step}.pt',map_location='cpu',weights_only=True)
                for k in ('network','optimizer','sampler_rng','cpu_rng','cuda_rng'): equal(ck[k],other[k])
                contiguous+=1
            files+=1
        n_runs+=1
    assert files==len(list(WEIGHTS.glob('*.pt')))==696
    assert n_runs==96 and updates==278400 and contiguous==36
    assert len(pd.read_csv(RESULTS/'lofo.csv'))==37*8
    fixed=pd.read_csv(RESULTS/'fixed_objectives.csv')
    assert len(fixed)==19*3*2*2
    signal=pd.read_csv(RESULTS/'native_clock.csv')
    assert len(signal)==9 and set(signal.split)=={'train','validation'}
    events=pd.read_csv(RESULTS/'event_metrics.csv')
    assert len(events)==1320 and events[['ap','recall','precision','fpr']].notna().all().all()
    summary=dict(flight_horizon_rows=len(data),new_runs=n_runs,new_checkpoints=files,new_optimizer_updates=updates,
                 archived_original_model_seed_runs=15,full_initialization_runs=n_runs-18,
                 paired_schedule_continuations=18,matched_early_L2_prefix_checkpoints=contiguous,
                 archive_recomputed_metric_max=float(pd.read_csv(RESULTS/'s0_archive_check.csv').max_abs.max()),
                 train_flights=5,development_flights=4,train_windows=1076,development_windows=1521)
    (RESULTS/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__': main()
