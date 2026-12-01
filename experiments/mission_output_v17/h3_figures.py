"""Paired error terms, representative flights, and conditional effects of stronger amplitude supervision."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from h3_loss import HERE, OUT, SEGMENTS, decomposition, v16


def main():
    dev,r=v16.data('dev')
    ids=np.flatnonzero(r.scope=='new_mission')
    frame=r.iloc[ids].reset_index(drop=True)
    y=dev['y'][ids,26:,5]
    archive=pd.read_csv(v16.HERE/'results/waves.csv')
    windows=[]
    for row in archive.itertuples():
        found=np.flatnonzero((frame.key==row.key)&(frame.idx==row.idx)&(frame.t_us==row.t_us))
        assert len(found)==1
        windows.append(found[0])
    model=np.load(HERE/'predictions/h3_amplitude_17.npy')[:,:,5]
    base=v16.archived(v16.AB_PHASE,17)[ids,:,5]
    leads=np.arange(20,1001,20)
    fig,axes=plt.subplots(3,1,figsize=(9,6.5),layout='constrained',sharex=True)
    for i,kind,ax in zip(windows,('ordinary','large','abrupt'),axes):
        ax.plot(leads,y[i],label='measured',color='black')
        ax.plot(leads,base[i],label='V2')
        ax.plot(leads,model[i],label='extra p amplitude loss')
        ax.axvline(200,color='grey',linestyle=':')
        ax.set(ylabel='p (rad/s)',title=kind)
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel('Lead (ms)')
    fig.savefig(HERE/'figures/h3_waves.png',dpi=150)
    del model,base
    rows=[]
    for seed in v16.SEEDS:
        candidate=np.load(HERE/'predictions'/f'h3_amplitude_{seed}.npy',mmap_mode='r')[:,:,5]
        baseline=v16.archived(v16.AB_PHASE,seed)[ids,:,5]
        for lo,hi in SEGMENTS:
            pred=baseline[:,lo:hi]
            obs=y[:,lo:hi]
            amp_pred=candidate[:,lo:hi]
            low=decomposition(pred,obs)['low']
            cx=pred-pred.mean(1,keepdims=True)
            cy=obs-obs.mean(1,keepdims=True)
            for (date,flight,aligned),ii in frame.assign(aligned=low).groupby(['date','flight','aligned']).indices.items():
                rows.append((seed,date,flight,aligned,lo+1,hi,len(ii),
                             ((pred[ii]-obs[ii])**2).sum(dtype='f8'),((amp_pred[ii]-obs[ii])**2).sum(dtype='f8'),
                             (cx[ii]*cy[ii]).sum(dtype='f8'),(cx[ii]**2).sum(dtype='f8')))
    pd.DataFrame(rows,columns='seed date flight aligned_low first last windows v2_sse amplitude_sse centered_cross centered_pred_ss'.split()).to_csv(OUT/'h3_strata.csv.gz',index=False)
    shapes=pd.read_csv(OUT/'h3_candidate_shape.csv.gz')
    for c in ('amp_sq','mean_sq','decorrelation'):
        shapes[c]*=shapes.n
    g=shapes.groupby(['arm','first','last'])[['mean_sq','amp_sq','decorrelation','n']].sum()
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),sharey=True,layout='constrained')
    for ax,arm in zip(axes,['V2','amplitude']):
        s=g.loc[arm].loc[[(1,10),(11,25),(26,50)]]
        v=s.iloc[:,:3].div(s.n,axis=0).set_axis(['20–200','220–500','520–1000'])
        v.set_axis(['mean','amplitude','correlation'],axis=1).plot.bar(ax=ax,rot=0,stacked=True)
        ax.set(title=arm,xlabel='Lead (ms)',ylabel='p MSE (rad²/s²)')
    fig.savefig(HERE/'figures/h3_error_terms.png',dpi=150)


if __name__=='__main__':
    main()
