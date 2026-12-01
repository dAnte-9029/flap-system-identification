"""Secondary physical descriptions of frozen V2 and task-level transfer checks."""
import numpy as np
import pandas as pd
from local import AXES, HERE, SEEDS, array, corr, prediction, rms, roster
from metrics import score
import os
from pathlib import Path


def main():
    r=roster('dev').query("scope=='new_mission'")
    rows=r.index.to_numpy()
    y=array('dev_y')[rows]
    split=r.reset_index(drop=True)
    cache=Path(os.environ.get('MISSION_V9_CACHE','/home/zn/flap-system-identification/.worktrees/mission-cross-date-v9/experiments/mission_cross_date/.cache'))
    phase=np.empty((len(rows),50),float)
    for key,ij in split.groupby('key').indices.items():
        with np.load(cache/(key+'.npz')) as z:
            starts=split.loc[ij,'idx'].to_numpy()
            stamps=starts[:,None]+np.arange(1,51)
            np.testing.assert_array_equal(z['time'][stamps],split.loc[ij,'t_us'].to_numpy()[:,None]+20000*np.arange(1,51))
            phase[ij]=z['phase'][stamps,0]
    # Gram-Schmidt orders the constant first, then the jointly estimated harmonics.
    basis=np.stack([np.ones_like(phase),np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase)],axis=-1)
    basis=np.linalg.qr(basis)[0]
    tr=np.asarray(array('train_u')[:,25:,0])
    train_edges=np.quantile(np.abs(np.diff(tr,axis=1)).sum(1),[1/3,2/3])
    u=array('dev_u')[rows,25:,0]
    active=np.searchsorted(train_edges,np.abs(np.diff(u,axis=1)).sum(1))
    detail=[]
    tasks=[]
    for seed in SEEDS:
        p=prediction('V2',seed)[rows]
        e=p-y[:,26:]
        c=np.einsum('ntf,nt->nf',basis,e[:,:,4])
        var=np.square(e[:,:,4]).mean(1)
        offset=c[:,0]**2/50
        harmonic=(c[:,1:]**2).sum(1)/50
        rest=var-offset-harmonic
        assert rest.min()>-1e-8
        for (date,flight),ij in split.groupby(['date','flight']).indices.items():
            for kind,ii in [('all',ij),*[(str(k),ij[active[ij]==k]) for k in (0,1,2)]]:
                if len(ii)==0:continue
                delta_y=np.diff(y[ii,25:,7],axis=1)
                delta_p=np.diff(np.column_stack([y[ii,25,7],p[ii,:,7]]),axis=1)
                detail.append(dict(seed=seed,date=date,flight=flight,group=kind,n=len(ii),
                                   ref_q33=train_edges[0],ref_q67=train_edges[1],
                                   vD_offset_mse=offset[ii].mean(),vD_harmonic_mse=harmonic[ii].mean(),
                                   vD_remainder_mse=rest[ii].mean(),r_rmse=rms(e[ii,:,7],(0,1)),
                                   r_change_corr=float(corr(delta_y,delta_p,(0,1)))))
        archive=np.load(HERE/f'dev_correction_{seed}.npz')
        np.testing.assert_array_equal(archive['rows'],rows)
        for arm in ('V2','causal','oracle_lag100'):
            pred=p if arm=='V2' else p+archive[arm]
            tasks+=score(pred,'dev',r,arm,seed)
    d=pd.DataFrame(detail)
    d.to_csv(HERE/'physical_flights.csv',index=False)
    summary=d.groupby(['group','seed','date']).mean(numeric_only=True).groupby('group').mean()
    summary.to_csv(HERE/'physical_summary.csv')
    t=pd.DataFrame(tasks)
    t.to_parquet(HERE/'task_flights.parquet',index=False)
    t.groupby(['model','horizon','seed','date'])[AXES+['v_vec','w_vec','position_vec']].mean().groupby(['model','horizon']).mean().to_csv(HERE/'task_summary.csv')

if __name__=='__main__':main()
