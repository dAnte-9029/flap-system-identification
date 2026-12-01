from v16 import *
from scipy.fft import dct
import matplotlib.pyplot as plt
from analyze import BANDS
def main():
    b,r=data('dev')
    ids=np.flatnonzero(r.scope=='new_mission')
    r=r.iloc[ids].reset_index(drop=True)
    y=b['y'][ids,26:]; prev=b['y'][ids,25:26]
    labels,amp,jump=strata(r,prev,y)
    rows=[]; leads=[]; energy=[]
    stat=ck(COMBINED,17)['stats']
    normalized=np.asarray(stat['weights'])/np.square(stat['ys'])
    for name in ('P0','HistorySkip',COMBINED,AB_PHASE):
        for seed in SEEDS:
            pred=archived(name,seed)[ids]
            err=pred-y
            for (date,flight,task),ii in r.groupby(['date','flight','task']).indices.items():
                mse=np.square(err[ii]).mean(0)
                nd=mse*normalized
                leads.append(pd.DataFrame(dict(model=name,seed=seed,date=date,flight=flight,task=task,n=len(ii),ms=np.repeat(np.arange(1,51)*20,8),axis=np.tile(AXES,50),mse=mse.ravel(),loss_share=(nd/nd.sum(1,keepdims=True)).ravel())))
            spec=np.square(dct(err,axis=1,norm='ortho'))
            for band,mask in BANDS.items():
                en=spec[:,mask].sum(1)
                for (date,flight),ii in r.groupby(['date','flight']).indices.items():
                    energy.append(dict(model=name,seed=seed,date=date,flight=flight,n=len(ii),band=band,**dict(zip(AXES,en[ii].mean(0)))))
            for lo,hi in ((0,10),(10,25),(25,50),(0,50)):
                x=pred[:,lo:hi,5:];t=y[:,lo:hi,5:]
                xc=x-x.mean(1,keepdims=True);tc=t-t.mean(1,keepdims=True)
                sd=x.std(1);ratio=sd/t.std(1).clip(1e-8)
                corr=(xc*tc).mean(1)/(sd*t.std(1)).clip(1e-9)
                gain=((xc*tc).sum(1)/(xc**2).sum(1).clip(1e-9)).clip(0)
                error=x-t; interior=np.arange(lo+2,hi-2)
                shifts=[(np.square(pred[:,interior+s,5:]-y[:,interior,5:])).mean(1) for s in range(-2,3)]
                metrics=dict(mse=np.square(error).mean(1),bias=error.mean(1),peak_range_error=np.ptp(x,axis=1)-np.ptp(t,axis=1),sd_ratio=ratio,corr=corr,
                    rate_error=np.square(np.diff(error,axis=1)/.02).mean(1),aligned_low=(corr>=.5)&(ratio<.8),
                    aligned_low_mse=np.square(error).mean(1)*((corr>=.5)&(ratio<.8)),
                    bias_oracle_mse=np.square(xc-tc).mean(1),gain_oracle_mse=np.square(x.mean(1,keepdims=True)+xc*gain[:,None]-t).mean(1),
                    shift_support_mse=shifts[2],shift_oracle_mse=np.min(shifts,axis=0),
                    jump200=np.abs(pred[:,10,5:]-pred[:,9,5:]),true_jump200=np.abs(y[:,10,5:]-y[:,9,5:]))
                for (date,flight,kind),ii in r.assign(kind=labels).groupby(['date','flight','kind']).indices.items():
                    for j,axis in enumerate('pqr'):
                        rows.append(dict(model=name,seed=seed,date=date,flight=flight,kind=kind,axis=axis,n=len(ii),start=(lo+1)*20,end=hi*20,**{k:v[ii,j].mean() for k,v in metrics.items()}))
    pd.concat(leads).to_parquet(OUT/'lead.parquet',index=False)
    pd.DataFrame(rows).to_parquet(OUT/'shape.parquet',index=False)
    pd.DataFrame(energy).to_parquet(OUT/'spectrum.parquet',index=False)
    fig,axes=plt.subplots(3,2,figsize=(11,8),layout='constrained')
    wave=[]
    for kind,panel in zip(('ordinary','large','abrupt'),axes):
        ii=np.flatnonzero(labels==kind);v=jump if kind=='abrupt' else amp
        i=ii[np.argsort(v[ii])[len(ii)//2]]
        wave.append(r.iloc[i].to_dict())
        for j,ax in zip((5,6),panel):
            ms=np.arange(1,51)*20
            ax.plot(ms,y[i,:,j],color='black',label='measured')
            for name in ('P0','HistorySkip',COMBINED,AB_PHASE):
                ax.plot(ms,archived(name,17)[ids[i],:,j],label=name)
            ax.axvline(200,color='grey',ls=':')
            ax.set(title=kind+' '+AXES[j],xlabel='ms',ylabel='rad/s')
    axes[0,-1].legend(fontsize=6)
    fig.savefig(HERE/'figures/waves.png',dpi=150)
    pd.DataFrame(wave).to_csv(OUT/'waves.csv',index=False)
if __name__=='__main__':main()
