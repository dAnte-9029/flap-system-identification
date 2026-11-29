"""Common validation, fitted readouts and deployment-style single-window timing."""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from scipy.fft import dct

from models import CFG, HERE, RESULT, WEIGHTS, PhaseClock, load_split, restore
from common import full_scores, groups, event_features

AXES = ['roll','pitch','v_frame_x','v_frame_y','vD','p','q','r']
VECTOR = ['v_vec','w_vec','position_vec']
MODELS = list(CFG['models'])
SPECTRAL_BANDS = {'slow':slice(0,4), 'fund_band':slice(4,12), 'second_band':slice(12,22), 'high':slice(22,50)}


def run_windows(predictor, bundle, plan=None):
    if plan is None:
        plan = bundle['future']
    return torch.cat([predictor(h,u,o) for h,u,o in zip(bundle['x'][:,:26].split(128),plan.split(128),
                                                         bundle['origin_phase_hz'].split(128))])


def fit_output_heads(train, stats, seed, step):
    WEIGHTS.mkdir(parents=True,exist_ok=True)
    old = pd.read_csv(HERE.parent/'mission_phase_diagnostic/results/coefficients.csv').set_index(['seed','step'])
    ab = old.loc[(seed,step),['a','b']].to_numpy()
    torch.save(torch.tensor(ab,dtype=torch.float32),WEIGHTS/f'M1_head_{seed}_{step}.pt')
    base,_ = restore('M0',seed,step,stats)
    clock = PhaseClock(stats)
    t0 = time.perf_counter()
    residual = (train['y'][:,26:]-run_windows(base,train)).numpy().astype(float).reshape(-1,8)
    xi = clock(train['x'][:,:26],train['future'],train['origin_phase_hz']).double().reshape(-1,4).numpy()
    coef,_,rank,_ = np.linalg.lstsq(xi,residual,rcond=None)
    fit_seconds = time.perf_counter()-t0
    assert rank==4
    torch.save(torch.from_numpy(coef).float(),WEIGHTS/f'M2_head_{seed}_{step}.pt')
    return fit_seconds


def band_scores(predicted, valid):
    error = (predicted-valid['y'][:,26:]).double().numpy()[:,:,[4,6]]
    spectrum = dct(error,axis=1,norm='ortho')**2/50
    rows = []
    for flight,ix in groups(valid):
        total = np.square(error[ix]).mean((0,1))
        bands = {name:spectrum[ix,sl].sum(1).mean(0) for name,sl in SPECTRAL_BANDS.items()}
        np.testing.assert_allclose(sum(bands.values()),total,atol=2e-12)
        for name,power in dict(total=total,**bands).items():
            rows.append(dict(flight=flight,band=name,vD=power[0],q=power[1]))
    return rows


def timing(net,valid):
    # One call includes history encoding, frequency/phase generation when used, rollout and readout.
    ix = torch.arange(100)*len(valid['x'])//100
    args = [(valid['x'][i:i+1,:26],valid['future'][i:i+1],valid['origin_phase_hz'][i:i+1]) for i in ix.tolist()]
    for arg in args[:10]:
        net(*arg)
    times = []
    for arg in args:
        start = time.perf_counter_ns()
        net(*arg)
        times.append((time.perf_counter_ns()-start)/1e6)
    return dict(cpu_p50_ms=np.median(times),cpu_p90_ms=np.quantile(times,.9))


def steps_diagnostic(model,train,valid,stats):
    amp = np.quantile(abs(event_features(train)[1]),.75,axis=0)
    limits = train['u'][:,26:].numpy()
    lo,hi = limits.min((0,1)),limits.max((0,1))
    origin = valid['u'][:,26].numpy()
    base = valid['future'][:,:1].expand(-1,50,-1)
    reference = run_windows(model,valid,base)
    output = []
    for j,channel in enumerate(('roll','pitch','thrust')):
        support = ((origin>=lo)&(origin<=hi)).all(1)&(origin[:,j]-amp[j]>=lo[j])&(origin[:,j]+amp[j]<=hi[j])
        plan = base.clone()
        plan[:,:,j] += amp[j]/stats[3][j]
        delta = (run_windows(model,valid,plan)-reference).numpy()
        for flight,ix in groups(valid):
            ix = ix[support[ix]]
            for k in (9,24,49):
                output.append(dict(channel=channel,amplitude=amp[j],flight=flight,n=len(ix),time_s=(k+1)*.02,
                                   **dict(zip(AXES,delta[ix,k].mean(0)))))
    return output


@torch.inference_mode()
def main(seed,step,models):
    torch.set_num_threads(1)
    (train,v),stats = load_split('cpu')
    fit_seconds = fit_output_heads(train,stats,seed,step) if 'M2' in models else None
    metrics,bands,costs,responses,waves = [],[],[],[],[]
    for mid in models:
        net,ck = restore(mid,seed,step,stats)
        prediction = run_windows(net,v)
        assert torch.isfinite(prediction).all()
        row = dict(model=mid,seed=seed,step=step)
        for r in full_scores(prediction.numpy(),v,mid,'logged'):
            metrics.append(dict(r,**{'seed':seed,'step':step}))
        bands.extend(dict(row,**r) for r in band_scores(prediction,v))
        coeffs = 0 if net.head is None else net.head.numel()
        costs.append(dict(row,network_params=sum(p.numel() for p in net.parameters()),head_params=coeffs,
                          inherited_network_seconds=ck['seconds'] if mid in ('M1','M2') else 0.,
                          network_seconds=0. if mid in ('M1','M2') else ck['seconds'],
                          this_round_head_fit_seconds=fit_seconds if mid=='M2' else 0.,
                          frequency_fixed_scalars=0 if mid=='M0' else 3,**timing(net,v)))
        if step==3200:
            responses.extend(dict(row,**r) for r in steps_diagnostic(net,train,v,stats))
        if seed==17 and step==3200:
            for flight,ix in groups(v):
                i=ix[len(ix)//2]
                for k,y in enumerate(prediction[i].tolist()):
                    waves.append(dict(row,flight=flight,window_id=v['rows'].window_id[i],time_s=(k+1)*.02,
                                      **dict(zip(AXES,y)),**dict(zip(['truth_'+key for key in AXES],v['y'][i,k+26].tolist()))))
    tables=dict(per_flight=metrics,bands=bands,cost=costs,control=responses,waves=waves)
    # Allow archived arms and newly trained arms to be evaluated independently.
    dest = RESULT/'parts'
    dest.mkdir(exist_ok=True,parents=True)
    for name,rows in tables.items():
        if rows:
            for mid,table in pd.DataFrame(rows).groupby('model'):
                table.to_csv(dest/f'{name}_{seed}_{step}_{mid}.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int)
    parser.add_argument('--step',type=int)
    parser.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    args=parser.parse_args()
    for seed in ([args.seed] if args.seed is not None else CFG['seeds']):
        for step in ([args.step] if args.step is not None else CFG['checkpoints']):
            main(seed,step,args.models)
