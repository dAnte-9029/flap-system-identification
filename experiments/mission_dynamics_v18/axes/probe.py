"""Per-lead 8-output ridge. Fit OOF residuals only, then transfer the same weights to development."""
import numpy as np
import pandas as pd
from local import AXES, BANDS, EXP, HERE, SEEDS, V2, array, prediction, rms, roster
from scipy.linalg import solve

ARMS=('causal','oracle_lag100')
RIDGE=.03


def source(split, rows):
    y=array(split+'_y')[rows]
    u=array(split+'_u')[rows]
    head=array(split+'_head')[rows]
    phase=array(split+'_phase')[rows]
    # History-only filters with a fixed physical extent and sparse raw samples.
    h=y[:,:26]
    fixed=np.column_stack([h[:,[0,10,20,24,25]].reshape(len(h),-1),
                          h.mean(1),h.std(1),head[:,[0,10,20],0],
                          u[:,[0,10,20,25]].reshape(len(h),-1),np.sin(phase[:,0]),
                          np.cos(phase[:,0]),phase[:,1]])
    return fixed,u[:,26:],y[:,26:]


def design(fixed,u,pred,y,k,oracle):
    x=np.column_stack([fixed,u[:,k],u[:,:k+1].mean(1),pred[:,k],pred[:,max(0,k-4)]])
    if oracle:
        prior=y[:,k-5]-pred[:,k-5] if k>=5 else np.zeros_like(pred[:,k])
        x=np.column_stack([x,prior])
    return np.asarray(x,dtype='f8')


def ridge(x,y,w):
    w=w/w.sum()
    mu=w@x
    center=x-mu
    sd=np.sqrt(w@(center**2)).clip(1e-5)
    z=center/sd
    moment=(z*w[:,None]).T
    slope=solve(moment@z+RIDGE*np.eye(z.shape[1]),moment@y,assume_a='pos')/sd[:,None]
    return np.vstack([w@y-mu@slope,slope])


def predict(x,b):
    return x@b[1:]+b[0]


def summarize(frame,pred,y,corr,label,seed):
    rows=[]
    for (date,flight),ii in frame.groupby(['date','flight']).indices.items():
        e=y[ii]-pred[ii]
        for band,(lo,hi) in BANDS.items():
            raw=e[:,lo:hi].astype(float)
            base=rms(raw,(0,1))
            for arm,delta in corr.items():
                post=rms(raw-delta[ii,lo:hi],(0,1))
                for j,axis in enumerate(AXES):
                    rows.append((label,seed,date,flight,band,arm,axis,len(ii),base[j],post[j]))
    return rows


def weights(frame):
    return 1/(frame.groupby('date').flight.transform('nunique')*frame.groupby(['date','flight']).date.transform('size')).to_numpy()


def main():
    r=roster('train')
    p=np.full((len(r),50,8),np.nan,'f4')
    for fold in range(3):
        with np.load(EXP/'mission_angular_v16/predictions'/f'{V2}_fold{fold}.npz') as z:
            ii=z['rows']
            np.testing.assert_array_equal(ii,np.flatnonzero(r.fold==fold))
            p[ii]=z['pred']
    assert np.isfinite(p).all()
    fixed,u,y=source('train',r.index)
    test=roster('dev').query("scope=='new_mission'")
    assert set(test.date).isdisjoint(r.date)
    fixed2,u2,y2=source('dev',test.index)
    pp={s:prediction('V2',s)[test.index] for s in SEEDS}
    corr={arm:np.empty_like(p) for arm in ARMS}
    transfer={s:{arm:np.empty_like(pp[s]) for arm in ARMS} for s in SEEDS}
    coef={}
    folds=[(np.flatnonzero((r.fold==f)&(r.date!=d)),np.flatnonzero(r.date==d),d) for (f,d) in r.groupby(['fold','date']).groups]
    weight=weights(r)
    for k in range(50):
        error=y[:,k]-p[:,k]
        for arm in ARMS:
            oracle=arm=='oracle_lag100'
            x=design(fixed,u,p,y,k,oracle)
            for fit,held,date in folds:
                b=ridge(x[fit],error[fit],weight[fit])
                corr[arm][held,k]=predict(x[held],b)
                coef[f'{arm}_{date}_{k}']=b.astype('f4')
            b=ridge(x,error,weight)
            coef[f'{arm}_transfer_{k}']=b.astype('f4')
            for s in SEEDS:
                x2=design(fixed2,u2,pp[s],y2,k,oracle)
                transfer[s][arm][:,k]=predict(x2,b)
        if k%10==0:print(k,flush=True)
    np.savez_compressed(HERE/'ridge_weights.npz',**coef)
    out=summarize(r,p,y,corr,'oof',17)
    for s in SEEDS:
        out+=summarize(test,pp[s],y2,transfer[s],'dev',s)
        np.savez_compressed(HERE/f'dev_correction_{s}.npz',rows=test.index.to_numpy(),
                            **{arm:val for arm,val in transfer[s].items()})
    np.savez_compressed(HERE/'oof_correction.npz',rows=r.index.to_numpy(),**corr)
    d=pd.DataFrame(out,columns='split seed date flight horizon arm axis n base_rmse rmse'.split())
    d.to_parquet(HERE/'probe_flights.parquet',index=False)
    dates=d.groupby(['split','seed','date','horizon','arm','axis'])[['base_rmse','rmse']].mean().reset_index()
    dates.to_csv(HERE/'probe_dates.csv',index=False)
    g=dates.groupby(['split','date','horizon','arm','axis'])[['base_rmse','rmse']].mean().reset_index()
    g['wins']=(g.rmse<g.base_rmse).astype(int)
    g=g.groupby(['split','horizon','arm','axis']).agg(base_rmse=('base_rmse','mean'),rmse=('rmse','mean'),dates_won=('wins','sum'),n_dates=('wins','count'))
    g['rmse_gain_pct']=100*(1-g.rmse/g.base_rmse)
    g['macro_skill']=1-(g.rmse/g.base_rmse)**2
    g.to_csv(HERE/'probe_summary.csv')
if __name__=='__main__':main()
