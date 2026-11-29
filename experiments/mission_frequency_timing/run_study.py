"""Mission round five. Run with the repository's flap-train-gpu interpreter on CPU."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch

from delay import delay_profile, predict_delay, step_curves
from native import inspect_bundle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'mission_frequency'))
import study as v4

OUT = HERE/'results'
SEEDS = (17, 23, 42)
BUDGETS = (1600, 3200)


def residual(net, bundle, stats):
    y = v4.physical(v4.rollout(net, bundle, bundle['future']), stats)[:, :, 6]
    return (bundle['y'][:, 26:, 6].numpy()-y).astype(float)


def same_as_archive(current, name, keys, fields):
    archive = pd.read_csv(v4.OUT/name)
    matched = current.merge(archive, on=keys, suffixes=('', '_v4'), validate='one_to_one')
    assert len(matched) == len(current)
    for field in fields:
        np.testing.assert_allclose(matched[field], matched[field+'_v4'], atol=2e-6, rtol=0)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    (train, valid), stats = v4.load_data('local','cpu')
    ut, ft, phase_train = v4.load_windows(train)
    u, f, phase_valid = v4.load_windows(valid)
    model, profile = delay_profile(ut, ft, v4.groups(train))
    old = json.loads((v4.OUT/'frequency_models.json').read_text())['thrust']
    models = [('thrust', old['p'], np.array(old['coef'][1:])/old['scale'], v4.DELAYS,
               lambda x: v4.predict(old, v4.design(x, [1]), np.array([4.]))),
              ('pure_delay', model['p'], [model['gain']], [model['delay']],
               lambda x: predict_delay(model, x, np.array([4.])))]
    steps = step_curves(models, v4.DT)
    paths = {}
    clocks, chain, projections, lag_terms = [], [], [], []
    lags = pd.read_csv(v4.OUT/'lags.csv').query("input=='pitch' and form=='change'")
    peaks = lags.loc[lags.r.abs().groupby(lags.flight).idxmax()].set_index('flight').lag_s
    for name, bundle, freq, phase in [('train', train, ft, phase_train), ('validation', valid, f, phase_valid)]:
        native, timings, tecs, harmonics, lag = inspect_bundle(v4.ROOT, bundle, name, peaks)
        paths[name] = dict(**native, D=phase[:, 1:], logged_f_oracle=phase[:, :1]+v4.integrate(freq[:,26:],freq[:,25]))
        clocks.extend(timings)
        chain.extend(tecs)
        projections.extend(harmonics)
        lag_terms.extend(lag)
    vg = v4.groups(valid)
    rates = dict(thrust=v4.predict(old, v4.design(u, [1]), f[:,25]), pure_delay=predict_delay(model,u,f[:,25]))
    observed_mean = (np.unwrap(phase_valid, axis=1)[:,-1]-phase_valid[:,0])/(2*np.pi)
    frequencies = []
    for case, rate in rates.items():
        increment = v4.integrate(rate, f[:,25])
        paths['validation'][case] = phase_valid[:,:1]+increment
        for flight, ix in vg:
            frequencies.append(dict(case=case, flight=flight, windows=len(ix),
                                    logged_frequency_rmse=np.mean((rate[ix]-f[ix,26:])**2)**.5,
                                    mean_frequency_rmse=np.mean((increment[ix,-1]/(2*np.pi)-observed_mean[ix])**2)**.5))
    coefficients = pd.read_csv(v4.V3/'results/coefficients.csv').set_index(['seed','step'])
    qmetrics, heads = [], []
    for seed in SEEDS:
        for step in BUDGETS:
            net = v4.load_net('koopman', seed, step, stats)
            ey, ty = residual(net, valid, stats), residual(net, train, stats)
            frozen = coefficients.loc[(seed,step), ['a','b']].to_numpy()
            for case, phase in paths['validation'].items():
                fits = {'frozen_v3': frozen}
                if case in paths['train']:
                    x = v4.cs(2*paths['train'][case]).reshape(-1,2)
                    fits['clock_matched_train'] = np.linalg.lstsq(x,ty.ravel(),rcond=None)[0]
                    if case=='D':
                        np.testing.assert_allclose(fits['clock_matched_train'], frozen, atol=2e-6)
                for fit, ab in fits.items():
                    heads.append(dict(seed=seed,step=step,case=case,head=fit,a=ab[0],b=ab[1]))
                    rows = v4.score(case,phase,ey,phase_valid[:,1:],ab,vg,seed,step)
                    qmetrics.extend(dict(r,head=fit) for r in rows)
    q = pd.DataFrame(qmetrics)
    freq_df = pd.DataFrame(frequencies)
    same_as_archive(q.query("case in ['D','thrust','logged_f_oracle'] and head=='frozen_v3'"),
                    'q_metrics.csv', ['seed','step','case','flight'], ['q_rmse','band_mse','q_10','q_25','q_50'])
    same_as_archive(freq_df.query("case=='thrust'"), 'frequency.csv', ['case','flight'],
                    ['logged_frequency_rmse','mean_frequency_rmse'])
    proj = pd.DataFrame(projections)
    keys = ['split','flight','interval','harmonic']
    total = proj.query("term=='published_pitch'")[keys+['cos_deg','sin_deg']]
    paired = proj.merge(total,on=keys,validate='many_to_one',suffixes=('','_pitch'))
    paired['power'] = paired.samples*paired.peak_deg**2
    paired['pitch_power'] = paired.samples*(paired.cos_deg_pitch**2+paired.sin_deg_pitch**2)
    paired['dot'] = paired.samples*(paired.cos_deg*paired.cos_deg_pitch+paired.sin_deg*paired.sin_deg_pitch)
    by_flight = paired.groupby(['split','flight','harmonic','term'])[['samples','power','pitch_power','dot']].sum().reset_index()
    by_flight['rms_peak_deg'] = np.sqrt(by_flight.power/by_flight.samples)
    by_flight['signed_share'] = by_flight['dot']/by_flight.pitch_power
    q = q.rename(columns={k:k+'_vs_grid_D' for k in q if k.startswith('phase2_')})
    OUT.mkdir(exist_ok=True)
    for name, table in [('train_delay_profile',profile),('frequency',freq_df),('frequency_steps',steps),
                        ('clocks',clocks),('tecs',chain),('tecs_harmonics',proj),
                        ('tecs_flight',by_flight),('tecs_lag',lag_terms),('q_metrics',q),('harmonic_heads',heads)]:
        pd.DataFrame(table).to_csv(OUT/(name+'.csv'),index=False)
    print('train-only winner',model)
    print(freq_df.groupby('case')[['logged_frequency_rmse','mean_frequency_rmse']].mean())
    print(q.query('step==3200').groupby(['head','case'])[['q_rmse','band_mse']].mean())


if __name__=='__main__':
    main()
