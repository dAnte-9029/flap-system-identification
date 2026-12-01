"""Frozen V2 reset factorial on admitted new-Mission dev origins, in physical units."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mission_angular_v16"))
from v16 import AB_PHASE, SEEDS, AXES, array, roster, ck, build, Predictor, archived, GRID_CACHE
from support import angles, rotate
from scoring import settings

DT = .02
RESETS = (5, 10, 25)
MODES = ("R1", "R2", "R3", "R4")


def heading_rate(motion):
    phi, theta = motion[..., 0], motion[..., 1]
    assert np.min(np.abs(np.cos(theta))) > .1
    return (np.sin(phi)*motion[..., 6] + np.cos(phi)*motion[..., 7])/np.cos(theta)


def relative_yaw(origin, future):
    rate = heading_rate(np.concatenate([origin[:, None], future], axis=1))
    return np.cumsum(.5 * DT * (rate[:, 1:]+rate[:, :-1]), axis=1)


def relative_history(truth, sim, measured_heading, estimated_heading, k, mode):
    start = 26 - k
    # Every comparison inherits the same observed pre-origin prefix.
    y = truth[:, k:k+26].copy()
    yaw = measured_heading[:, k:k+26].copy()
    if mode in ("R2", "R3"):
        y[:, start:-1] = sim[:, :k-1]
        yaw[:, start:-1] = estimated_heading[:, :k-1]
    if mode in ("R2", "R4"):
        y[:, -1] = sim[:, k-1]
        yaw[:, -1] = estimated_heading[:, k-1]
    origin_heading = yaw[:, -1:]
    y[..., 2:5] = rotate(y[..., 2:5], origin_heading)
    head = np.stack([np.sin(yaw-origin_heading), np.cos(yaw-origin_heading)], axis=-1).astype('f4')
    return y, head, origin_heading


def predictions(net, hist, tape, heading, length):
    # Removing B is evaluated at inference with the identical frozen backbone.
    base = net.net.baseline(hist, tape)
    short = net.net.correction(net.net.waveform(hist), base)
    corrected = base.clone()
    corrected[:, :10, 5:] += short
    def physical(tensor):
        value = (tensor[:, :length]*net.ys + net.ym).numpy()
        value[..., 2:5] = rotate(value[..., 2:5], -heading)
        return value
    return physical(corrected), physical(base)


def raw_metadata(group):
    yaw = np.empty((len(group), 76))
    phi = np.empty((len(group), 76))
    for key, ix in group.groupby('key', sort=False).indices.items():
        g = group.iloc[ix]
        absolute = g.idx.to_numpy()[:, None] + np.arange(-25, 51)
        with np.load(GRID_CACHE / (key + ".npz")) as grid:
            tm = grid['time'][absolute]
            np.testing.assert_array_equal(tm[:, 25], g.t_us)
            assert np.all(np.diff(tm) == 20000)
            raw = angles(grid['q'][absolute])[2]
            yaw[ix] = raw - raw[:, 25:26]
            phi[ix] = grid['phase'][absolute, 0]
    return yaw, phi


def score(result, detail, key, window, target, pred, base):
    for b, values in (('full', pred), ('without_B', base)):
        error = values-target
        mse = np.square(error, dtype=np.float64).mean(0)
        for step, row in enumerate(mse):
            detail.append((*key, b, window+step+1, len(target), *row))
        for band, ix in (('suffix', np.arange(len(mse))),
                         ('first100', np.arange(5)), ('first200', np.arange(10)),
                         ('after200', np.arange(10,len(mse))), ('endpoint', [-1])):
            ax = np.sqrt(mse[ix].mean(0))
            result.append((*key, b, band, len(target), *ax, np.linalg.norm(ax[2:5]), np.linalg.norm(ax[5:])))


def fit_seed(seed, dates, targets, controls, origins, archived_head):
    net = Predictor(build(AB_PHASE), 'P2').eval()
    weights = ck(AB_PHASE, seed)
    assert (weights['stats'], weights['clock']) == settings('D2')
    net.net.load_state_dict(weights['network'])
    archive = archived(AB_PHASE, seed)
    result, detail, examples = [], [], {}
    max_diff = 0
    for (day, flight), group in dates.groupby(['date','flight']):
        ids = group.index.to_numpy()
        obs, ref = targets[ids], controls[ids]
        yaw, phase = raw_metadata(group)
        head = np.stack([np.sin(yaw[:, :26]), np.cos(yaw[:, :26])], axis=-1).astype('f4')
        np.testing.assert_allclose(head, archived_head[ids], atol=2e-6)
        fits = {}
        for i in range(0, len(ids), 128):
            take = slice(i, i+128)
            def add(key, pair):
                fits.setdefault(key, []).append(pair)
            y, u, hd = obs[take], ref[take], head[take]
            tx = torch.from_numpy(u)
            origin = torch.from_numpy(origins[ids[take]])
            h, t = net.encode_inputs(torch.from_numpy(y[:, :26]), torch.from_numpy(hd), tx, origin, None)
            original_angle = net.angles(tx, origin)
            current, minus = predictions(net, h, t, np.zeros((len(y),1)), 50)
            max_diff = max(max_diff, float(np.abs(current-archive[ids[take]]).max()))
            add((0,'R0','original'), (current,minus))
            est = relative_yaw(y[:,25], current)
            for k in RESETS:
                length = 50-k
                # Right padding lies strictly beyond the last scored absolute target.
                # The truncated control tape is left-aligned with the shortened lead.
                un = torch.cat([tx[:,k:], tx[:,-1:].expand(-1,k,-1)], dim=1)
                phase_delta = torch.from_numpy(phase[take, 25+k:26+k]) - original_angle[:, k-1:k]
                for mode in MODES:
                    state, head_k, heading = relative_history(y,current,yaw[take],est,k,mode)
                    ht, control = net.prepare(torch.from_numpy(state),torch.from_numpy(head_k),un,None,None)
                    for clock, shift in (('original',0.),('observed_phase',phase_delta)):
                        angles_k = original_angle[:, k:]+shift
                        angles_k = torch.cat([angles_k,angles_k[:,-1:].expand(-1,k)],dim=1)
                        tape = torch.cat([control, net.features(angles_k)], dim=-1)
                        add((k,mode,clock), predictions(net,ht,tape,heading,length))
        merged = {key: tuple(np.concatenate(items) for items in zip(*chunk)) for key,chunk in fits.items()}
        pre, minus = merged[(0,'R0','original')]
        ex = str(ids[len(ids)//2])
        examples[ex+'_target'] = obs[len(ids)//2]
        for k in RESETS:
            merged[(k,'R0','original')] = (pre[:,k:], minus[:,k:])
        for (k,mode,clock), (pr,ba) in merged.items():
            if k == 0:
                continue
            score(result,detail,(seed,day,flight,k*20,mode,clock),k,obs[:,26+k:],pr,ba)
            examples[f'{ex}_{k}_{mode}_{clock}'] = pr[len(ids)//2]
    assert max_diff < 2e-4, max_diff
    print(seed,'frozen archive agreement max',max_diff,flush=True)
    fields = 'seed date flight reset_ms model clock B'.split()
    pd.DataFrame(result,columns=fields+['band','windows',*AXES,'v_vec','w_vec']).to_parquet(HERE/f'flight_{seed}.parquet',index=False)
    pd.DataFrame(detail,columns=fields+['absolute_step','windows',*AXES]).to_parquet(HERE/f'lead_mse_{seed}.parquet',index=False)
    np.savez_compressed(HERE/f'examples_{seed}.npz', **examples)
    return max_diff


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    dates = roster('dev').query("scope == 'new_mission'")
    assert (len(dates),dates.flight.nunique(),dates.date.nunique())==(15727,34,5)
    inputs = [array(f'dev_{key}') for key in ('y','u','phase','head')]
    match = {seed: fit_seed(seed, dates, *inputs) for seed in SEEDS}
    import json
    (HERE/'parity.json').write_text(json.dumps(match,indent=2)+'\n')
    frame = pd.concat([pd.read_parquet(HERE/f'flight_{s}.parquet') for s in SEEDS])
    keys = ['reset_ms','model','clock','B','band']
    metrics = [*AXES,'v_vec','w_vec']
    dates = frame.groupby([*keys,'seed','date'])[metrics].mean()
    dates.to_csv(HERE/'date.csv')
    dates.groupby(keys)[metrics].mean().to_csv(HERE/'summary.csv')


if __name__ == '__main__':
    main()
