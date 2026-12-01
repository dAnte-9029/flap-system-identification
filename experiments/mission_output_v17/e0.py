"""Decompose held-command roll residuals with the exact V16 out-of-date donor indices."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
V16 = HERE.parent / 'mission_angular_v16'
sys.path.insert(0, str(V16))
from v16 import AB_PHASE, SEEDS, archived, array, ck, roster

RANGES = {'20–200': (0,10), '220–500': (10,25), '520–1000': (25,50),
          '220–1000': (10,50), '1000': (49,50)}
METHODS = ['base','both','replay','control','global','shuffled','replay_on_replay']


def correction_archive():
    library = np.load(V16 / 'weights/hold_library.npz')
    retrieval = np.load(V16 / 'predictions/hold_retrieval.npz')
    train_rows = library['rows']
    dev_rows = retrieval['rows']
    train = roster('train')
    dev = roster('dev').iloc[dev_rows].reset_index(drop=True)
    assert not set(dev.date) & set(train.date)
    location = pd.Index(train_rows)
    idx = location.get_indexer(retrieval['donors'].ravel()).reshape(-1,32)
    assert idx.min() >= 0
    hold, replay = [np.full((len(train_rows),50), np.nan) for _ in range(2)]
    for fold in range(3):
        with np.load(V16 / 'predictions' / f'{AB_PHASE}_fold{fold}.npz') as z:
            donor_pos = location.get_indexer(z['rows'])
            include = donor_pos >= 0
            hold[donor_pos[include]] = z['hold'][include,:,5]
            replay[donor_pos[include]] = z['pred'][include,:,5]
    label = array('train_y')[train_rows,26:,5]
    hold_error = label - hold
    replay_error = label - replay
    control_effect = replay - hold
    np.testing.assert_allclose(hold_error, library['OOF_residual'], atol=1e-6)
    # Same standardized donor bank and retrieval rule as V16. Only the learned
    # response attached to each donor changes. The V16 loader retains this key.
    state = {key: library[key] for key in library.files if key != 'OOF_residual'}
    np.savez_compressed(HERE/'weights/hold_control_response.npz',
                        OOF_residual=control_effect.astype('f4'), **state)
    rng = np.random.default_rng(17)
    shuffle = np.arange(len(hold))
    for group in train.iloc[train_rows].groupby('date').indices.values():
        shuffle[group] = rng.permutation(group)
    corrections = dict(both=hold_error[idx].mean(1), replay=replay_error[idx].mean(1),
                       control=control_effect[idx].mean(1), shuffled=hold_error[shuffle[idx]].mean(1),
                       global_mean=np.broadcast_to(hold_error.mean(0), (len(dev_rows),50)))
    np.testing.assert_allclose(corrections['both'], retrieval['correction'], atol=1e-6)
    np.testing.assert_allclose(corrections['both'], corrections['replay']+corrections['control'], atol=1e-9)
    np.savez_compressed(HERE/'predictions/e0.npz', rows=dev_rows, **{k:v.astype('f4') for k,v in corrections.items() if k!='global_mean'},
                        global_mean=hold_error.mean(0).astype('f4'))
    corrections['global'] = corrections.pop('global_mean')
    corrections['base'] = np.zeros_like(corrections['both'])
    corrections['replay_on_replay'] = corrections['replay']
    corrections = {k: np.column_stack([np.zeros((len(dev_rows),10)),v[:,10:]]) for k,v in corrections.items()}
    return dev_rows, train_rows, dev, corrections


def change_magnitude(rows, split, scale):
    controls = array(f'{split}_u')[rows,26:]
    return np.sqrt(np.square((controls-controls[:,:1])/scale).mean(-1))


def main():
    ids, donors, dev, corrections = correction_archive()
    y = array('dev_y')[ids,26:,5].astype(float)
    scale = np.asarray(ck(AB_PHASE,17)['stats']['us']).reshape(-1)
    train_change = change_magnitude(donors,'train',scale)
    dev_change = change_magnitude(ids,'dev',scale)
    bands, thresholds = {}, []
    for name,(lo,hi) in RANGES.items():
        limits = np.quantile(train_change[:,lo:hi].mean(1),[1/3,2/3])
        bands[name] = np.searchsorted(limits, dev_change[:,lo:hi].mean(1),side='right')
        thresholds.append((name,*limits))
    out = HERE/'results'
    pd.DataFrame(thresholds,columns=['range','q33','q67']).to_csv(out/'e0_thresholds.csv',index=False)
    rows, components, leads = [], [], []
    for seed in SEEDS:
        hold = np.load(V16/'predictions'/f'hold_base_{seed}.npy',mmap_mode='r')[:,:,5].astype(float)
        replay = archived(AB_PHASE,seed)[ids,:,5].astype(float)
        e_hold, e_replay, du = y-hold, y-replay, replay-hold
        np.testing.assert_allclose(e_hold,e_replay+du,atol=1e-12)
        for (day, flight),ii in dev.groupby(['date','flight']).indices.items():
            for method in METHODS:
                delta = corrections[method][ii]
                target = (e_replay if method=='replay_on_replay' else e_hold)[ii]
                lead_sse = np.square(target-delta).sum(0)
                leads.extend((seed,day,flight,method,20*(k+1),len(ii),s) for k,s in enumerate(lead_sse))
            for name,(lo,hi) in RANGES.items():
                for group,j in [('all',ii), *[(group,ii[bands[name][ii]==i]) for i,group in enumerate(('low','mid','high'))]]:
                    if not len(j):
                        continue
                    key = (seed,day,flight,name,group)
                    sl = np.s_[j,lo:hi]
                    a, b = e_replay[sl], du[sl]
                    s, t = corrections['replay'][sl], corrections['control'][sl]
                    n = a.size
                    components.append((*key,n,a.sum(),b.sum(),(a*a).sum(),(b*b).sum(),(a*b).sum(),
                                       (a*s).sum(),(a*t).sum(),(b*s).sum(),(b*t).sum(),(s*t).sum()))
                    for method in METHODS:
                        target = a if method=='replay_on_replay' else e_hold[sl]
                        c = corrections[method][sl]
                        raw, updated = np.square(target).sum(),np.square(target-c).sum()
                        dot,c2 = (target*c).sum(),(c*c).sum()
                        np.testing.assert_allclose(raw-updated,2*dot-c2,rtol=1e-9,atol=1e-9)
                        rows.append((*key,method,n,raw,updated,dot,c2,target.sum(),c.sum(),np.sqrt(updated/n)))
    keys='seed date flight horizon change'.split()
    m=pd.DataFrame(rows,columns=keys+'method n raw_sse sse dot correction_sse target_sum correction_sum rmse'.split())
    m.to_parquet(out/'e0_flights.parquet',index=False)
    parts=pd.DataFrame(components,columns=keys+'n a_sum b_sum a2 b2 ab a_s a_t b_s b_t s_t'.split())
    parts.to_parquet(out/'e0_components.parquet',index=False)
    sums=parts.groupby(['horizon','change'])[parts.columns[5:]].sum()
    sums['hold_sse']=sums.a2+sums.b2+2*sums.ab
    sums['correlation']=(sums.ab-sums.a_sum*sums.b_sum/sums.n)/np.sqrt(
        (sums.a2-sums.a_sum**2/sums.n)*(sums.b2-sums.b_sum**2/sums.n))
    sums['interaction_gain']=-2*sums.s_t
    sums.to_csv(out/'e0_components_summary.csv')
    pd.DataFrame(leads,columns='seed date flight method ms n sse'.split()).to_parquet(out/'e0_leads.parquet',index=False)
    dates = m.groupby(['method','horizon','change','seed','date']).rmse.mean().reset_index()
    dates.to_csv(out/'e0_dates.csv',index=False)
    g = m.groupby(['method','horizon','change'])[['n','raw_sse','sse','dot','correction_sse','target_sum','correction_sum']].sum()
    g['skill']=1-g.sse/g.raw_sse
    g['gain_sse']=g.raw_sse-g.sse
    g['corr']=(g['dot']-g.target_sum*g.correction_sum/g.n)/np.sqrt((g.raw_sse-g.target_sum**2/g.n).clip(lower=0)*(g.correction_sse-g.correction_sum**2/g.n).clip(lower=0)).replace(0,np.nan)
    g['rmse_date_equal'] = dates.groupby(['method','horizon','change']).rmse.mean()
    g.to_csv(out/'e0_summary.csv')
    plot=g.xs('all',level='change').skill.unstack('method').loc[['220–500','520–1000']]
    ax=(100*plot[['both','replay','control','global','shuffled']]).plot.bar(rot=0)
    ax.set(ylabel='Held-command p SSE reduction (%)',xlabel='Lead (ms)')
    ax.figure.tight_layout(); ax.figure.savefig(HERE/'figures/e0.png',dpi=150);plt.close(ax.figure)


if __name__=='__main__':
    main()
