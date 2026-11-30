"""Focused causality, support, archive and artifact integrity checks."""
import runpy
from pathlib import Path
# The v1 archive contains a module also named evaluate. Load the v9 entry as a script.
v9=runpy.run_path(str(Path(__file__).resolve().with_name('evaluate.py')))
import json
import numpy as np
import pandas as pd
import torch
from catalog import HERE,RESULT,CACHE,RAW,SETTINGS,SEEDS,REPO,digest,BASE
from support import roster,inputs,HORIZONS,ID
from engine import WEIGHTS


@torch.inference_mode()
def main():
    assert WEIGHTS.resolve()==(HERE.parent/'mission_objective/weights').resolve()
    nets,stats,gpu=v9['locked_models']()
    ro=roster()
    r=ro[ro.domain=='G0'].iloc[0]
    with np.load(CACHE/(r.key+'.npz')) as source:c=dict(source)
    orig=np.array([r.idx])
    x,u,o,*_=inputs(c,orig,stats)
    for name in ('phase','rates','age','q','pos','vel'):
        c[name][r.idx+1:]=np.nan
    x2,u2,o2,*_=inputs(c,orig,stats)
    for a,b in zip([x,u,o],[x2,u2,o2]):np.testing.assert_array_equal(a,b)
    x,u,o=map(v9['to_gpu'],[x,u,o])
    checks=[]
    for (model,seed),net in nets.items():
        ref=net(x,u,o)
        for k in [1,10,31,49]:
            changed=u.clone()
            changed[:,k:]+=1.25
            trial=net(x,changed,o)
            diff=(ref[:,:k]-trial[:,:k]).abs().max().item()
            assert diff<3e-5,(model,seed,k,diff)
            checks.append(dict(model=model,seed=seed,k=k,max_prefix_abs=diff,tail_abs=(ref[:,k:]-trial[:,k:]).abs().max().item()))
    pd.DataFrame(checks).to_csv(RESULT/'causality.csv',index=False)
    support=ro[ro.domain!='TRAIN'].groupby(ID).size().sort_index()
    m=pd.read_csv(RESULT/'metrics_task_flight.csv.gz')
    assert not m.duplicated(ID+['model','seed','horizon']).any()
    assert np.isfinite(m.select_dtypes('number')).all().all()
    assert set(m.model)==set(SETTINGS)|{'HoldState','ConstantVelocity','PhaseOracle'}
    for (name,seed,hor),g in m.groupby(['model','seed','horizon']):
        got=g.set_index(ID).n.sort_index()
        assert got.equals(support.rename('n'))
    for name,g in m.groupby('model'):
        assert set(g.seed)==(set(SEEDS) if name not in ('HoldState','ConstantVelocity') else {0})
        assert set(g.horizon)==set(HORIZONS)
    inv=pd.read_csv(RESULT/'inventory.csv').set_index('log')
    assert inv.loc[ro.log.unique(),'status'].eq('admitted').all()
    n=pd.read_csv(RESULT/'native_gyro_flight.csv')
    assert len(n)==len(ro.groupby(['domain','date','flight']))
    # Independent arithmetic verification against the committed v8 per-flight table.
    d=pd.read_csv(RESULT/'g0_absolute_differences.csv.gz')
    peak=d.drop(columns=['model','seed','flight','horizon']).abs().max().max()
    assert len(d)==7*3*4*4 and peak<5e-5
    results=dict(source=BASE,gpu_uuid=gpu,train_updates=0,checkpoints=len(nets),preregistered_origins=len(ro),
        forecast_origins=int(support.sum()),flight_task_cells=len(support),g0_archived_rows=len(d),g0_max_abs=peak,
        max_causal_prefix_abs=max(a['max_prefix_abs'] for a in checks),prefix_checks=len(checks),
        withheld_future_measurement_inputs_identical=True,protected_paths_excluded=int(inv.protected.sum()))
    (RESULT/'verification.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results)


if __name__=='__main__':main()
