"""Paired model contrasts, exposure strata, and matched task/domain summaries."""
from aggregate import *
from support import roster

CONTRASTS=[('Transformerphase','Transformer'),('Transformerphase','AngTanh'),('Transformerphase','M5'),
           ('Transformerphase','M6'),('Transformerphase','GRU'),('Transformerphase','TCN'),('AngTanh','M5'),
           ('PhaseOracle','Transformerphase')]


def contrasts():
    raw=pd.read_csv(RESULT/'metrics_task_flight.csv.gz')
    ro=roster()
    hist=ro[PAIR+['task','history']].drop_duplicates()
    assert not hist.duplicated(PAIR+['task']).any()
    flights=raw.merge(hist,on=PAIR+['task'],validate='many_to_one')
    for key in ('task','history'):
        tab=weighted(flights,PAIR+['seed','model','horizon',key],MEAS,True) if key!='task' else flights
        days=tab.groupby(['domain','date',key,'seed','model','horizon'])[MEAS].mean().reset_index()
        days.groupby(['domain',key,'model','horizon'])[MEAS].mean().to_csv(RESULT/f'{key}_date_equal.csv.gz')
    all_results=[]
    for level in ['date','flight']:
        d=pd.read_csv(RESULT/f'metrics_{level}.csv.gz')
        ids=['domain','date']+(['flight'] if level=='flight' else [])+['horizon']
        tab=d.groupby(ids+['model'])[SCORES].mean()
        for candidate,reference in CONTRASTS:
            a,b=[tab.xs(m,level='model') for m in (candidate,reference)]
            gains=(b-a).reset_index()
            for (dom,hor),g in gains.groupby(['domain','horizon']):
                for v in SCORES:
                    all_results.append(dict(domain=dom,horizon=hor,unit=level,metric=v,candidate=candidate,reference=reference,
                       improved=(g[v]>0).sum(),n=len(g),mean_gain=g[v].mean()))
    pd.DataFrame(all_results).to_csv(RESULT/'model_contrasts.csv.gz',index=False)
    d=pd.read_csv(RESULT/'bands_flight.csv.gz')
    ix=PAIR+['band']
    d=d.groupby(ix+['model'])[['vD','p','q']].mean()
    gains=(d.xs('Transformer',level='model')-d.xs('Transformerphase',level='model')).reset_index()
    gains.to_csv(RESULT/'phase_band_gain_flight.csv.gz',index=False)
    gains.groupby(['domain','date','band'])[['vD','p','q']].mean().to_csv(RESULT/'phase_band_gain_date.csv')
    # Each window occurs in exactly one flight/task cell of each model/seed combination.
    count=ro.query("domain!='TRAIN'").groupby(ID).size()
    for (m,s),g in raw[raw.horizon=='wave'].groupby(['model','seed']):
        np.testing.assert_array_equal(count,g.set_index(ID).n.reindex(count.index))
    print('checks passed for',len(count),'common flight/task groups')


if __name__=='__main__': contrasts()
