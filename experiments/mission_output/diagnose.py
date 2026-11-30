"""Window, waveform, condition and expert diagnostics on cached predictions."""
from itertools import combinations
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from metrics import *

def vector_errors(e):
    return np.stack([(e[:,:,s]**2).sum(-1).mean(1) for s in (slice(2,5),slice(5,8))],axis=1)

def waveform(y,p,h):
    e=p-y
    d=np.diff(y,axis=1);dp=np.diff(p,axis=1)
    # Per-window lag maximizing demeaned correlation within +/- 100 ms.
    lags=np.arange(-5,6)
    core=y[:,5:-5];core=core-core.mean(1,keepdims=True)
    correlations=[]
    for lag in lags:
        z=p[:,5+lag:45+lag];z=z-z.mean(1,keepdims=True)
        correlations.append((z*core).sum(1)/np.maximum(np.linalg.norm(z,axis=1)*np.linalg.norm(core,axis=1),1e-10))
    lag=lags[np.argmax(correlations,axis=0)]
    return dict(bias=e.mean(1),trend_error=e[:,-10:].mean(1)-e[:,:10].mean(1),
                range_error=np.ptp(p,axis=1)-np.ptp(y,axis=1),lag_ms=20*lag,
                diff_rmse=np.sqrt(((dp-d)**2).mean(1)),peak_error=p.max(1)-y.max(1),
                trough_error=p.min(1)-y.min(1),direction_wrong=((p-h)*(y-h)<0).mean(1),
                extreme_time_abs_ms=20*np.abs(p.argmax(1)-y.argmax(1)))

def main():
    frame=roster('dev').query("scope=='new_mission'")
    ix=frame.index.to_numpy()
    y=array('dev_y')[ix,26:];hist=array('dev_y')[ix,:26];u=array('dev_u')[ix]
    result=[];lead=[];axes=[];groups=[];corr=[];case=[];cond=[];wc=[];pairs=[];cross=[];advantages=[]
    for seed in SEEDS:
        nets={n:array(f'dev_{n}_{seed}')[ix] for n in MODELS}
        p=nets['P0'];e=p-y;ve=vector_errors(e)
        normalization=ve.mean(0)
        amplitude=np.ptp(p,axis=1)
        errors={n:vector_errors(v-y) for n,v in nets.items()}
        features={'origin_speed':np.linalg.norm(hist[:,-1,2:5],axis=-1),
                  'origin_maneuver':np.linalg.norm(hist[:,-1,5:],axis=-1),
                  'predicted_rate':np.abs(np.diff(p[:,:,5:],axis=1)).mean((1,2))}
        for j,a in enumerate(AXES):
            features['origin_'+a]=hist[:,-1,j]
            features['history_range_'+a]=np.ptp(hist[:,:,j],axis=1)
            features['pred_range_'+a]=amplitude[:,j]
            features['pred_mean_'+a]=p[:,:,j].mean(1)
        for j,a in enumerate(['roll','pitch','thrust']):
            features['history_control_'+a]=np.ptp(u[:,:26,j],axis=1)
            features['planned_control_'+a]=np.ptp(u[:,26:,j],axis=1)
        for name,x in features.items():
            rank=pd.Series(x).rank()
            bins=pd.qcut(rank,4,labels=False,duplicates='drop')
            for j,g in enumerate(['v','w']):
                cond.append(dict(seed=seed,feature=name,target=g,rho=spearmanr(x,ve[:,j]).statistic,
                                 low_mse=ve[bins==bins.min(),j].mean(),high_mse=ve[bins==bins.max(),j].mean()))
        rms=np.sqrt((e**2).mean(1))
        for label in ('date','flight','config'):
            for key,ii in frame.groupby(label).indices.items():
                for j,a in enumerate(AXES):
                    z=e[ii,:,j]
                    groups.append(dict(seed=seed,group=label,key=key,axis=a,n=len(ii),rmse=np.sqrt((z*z).mean()),
                                       bias=z.mean(),mae=np.abs(z).mean()))
        for k,v in waveform(y,p,hist[:,-1:]).items():
            for j,a in enumerate(AXES):
                wc.append(dict(seed=seed,metric=k,axis=a,mean=v[:,j].mean(),median=np.median(v[:,j]),
                               abs_mean=np.abs(v[:,j]).mean()))
        for j,a in enumerate(AXES):
            z=e[:,:,j];m=(z*z).mean(1);ab=np.abs(z)
            q=np.quantile(ab,[.5,.9,.95,.99])
            axes.append(dict(seed=seed,axis=a,rmse=np.sqrt(m.mean()),mae=ab.mean(),bias=z.mean(),
                             p50=q[0],p90=q[1],p95=q[2],p99=q[3],
                             vector_share=m.mean()/normalization[int(j>=5)] if j>=2 else np.nan,
                             top1_mse=np.sort(m)[-int(np.ceil(.01*len(m))):].sum()/m.sum(),
                             top10_mse=np.sort(m)[-int(np.ceil(.10*len(m))):].sum()/m.sum()))
            for k in range(50):
                lead.append(dict(seed=seed,axis=a,lead_ms=20*(k+1),rmse=np.sqrt((z[:,k]**2).mean()),
                                 bias=z[:,k].mean(),mae=ab[:,k].mean()))
        for i,j in combinations(range(8),2):
            cross.append(dict(seed=seed,a=AXES[i],b=AXES[j],
                              true_corr=np.corrcoef(y[:,:,i].ravel(),y[:,:,j].ravel())[0,1],
                              predicted_corr=np.corrcoef(p[:,:,i].ravel(),p[:,:,j].ravel())[0,1],
                              residual_corr=np.corrcoef(e[:,:,i].ravel(),e[:,:,j].ravel())[0,1]))
        for a,b in combinations(MODELS,2):
            ea=nets[a]-y;eb=nets[b]-y
            for j,axis in enumerate(AXES):
                corr.append(dict(seed=seed,a=a,b=b,axis=axis,rho=np.corrcoef(ea[:,:,j].ravel(),eb[:,:,j].ravel())[0,1]))
        for name,v in nets.items():
            result.extend(score(v,'dev',frame,name,seed))
            for j,target in enumerate(('v','w')):
                hard=ve[:,j]>=np.quantile(ve[:,j],.9)
                case.append(dict(seed=seed,name=name,target=target,hard_mse=errors[name][hard,j].mean(),
                                 p0_hard_mse=ve[hard,j].mean(),wins=(errors[name][:,j]<ve[:,j]).mean()))
                for key,ii in frame.groupby('config').indices.items():
                    advantages.append(dict(seed=seed,model=name,target=target,config=key,n=len(ii),
                                           win_share=(errors[name][ii,j]<ve[ii,j]).mean(),
                                           mse_delta=(errors[name][ii,j]-ve[ii,j]).mean()))
        table=frame[['date','flight','idx']].copy()
        for name in MODELS:
            for j,g in enumerate(('v','w')): table[name+'_'+g]=errors[name][:,j]
        table['seed']=seed;pairs.append(table)
        stack=np.stack(list(nets.values()))
        for j,axis in enumerate(['velocity','rate']):
            best=np.argmin([m[:,j] for m in errors.values()],axis=0)
            result.extend(score(stack[best,np.arange(len(ix))],'dev',frame,'Oracle_'+axis,seed))
        result.extend(score(stack.mean(0),'dev',frame,'mean6',seed))
        result.extend(score((p+nets['TransformerD1'])/2,'dev',frame,'mean_P0_D1',seed))
        if seed==17:
            s=(ve/normalization).sum(1)
            inds=[np.abs(s-np.quantile(s,q)).argmin() for q in (.5,.99)]
            inds.append(np.abs(s-(errors['TransformerD1']/normalization).sum(1)).argmax())
            frame.iloc[inds].assign(selection=['median','p99','disagreement']).to_csv(RESULT/'windows.csv',index=False)
            for i,tag in zip(inds,['median','p99','disagreement']):
                fig,axs=plt.subplots(4,2,figsize=(12,10),sharex=True,layout='constrained')
                for j,ax in enumerate(axs.flat):
                    ax.plot(np.arange(1,51)*.02,y[i,:,j],color='black',lw=2,label='observed')
                    for n in MODELS:ax.plot(np.arange(1,51)*.02,nets[n][i,:,j],lw=.9,label=n)
                    ax.set_ylabel(AXES[j]+' ('+('rad' if j<2 else 'm/s' if j<5 else 'rad/s')+')')
                    ax.set_xlabel('Lead (s)')
                axs[0,0].legend(fontsize=7,ncol=3)
                fig.suptitle(f'{tag} | {frame.iloc[i].key} | idx {frame.iloc[i].idx}')
                fig.savefig(RESULT/f'{tag}.png',dpi=125);plt.close(fig)
    for name,rows in [('axes',axes),('lead',lead),('waveform',wc),('conditions',cond),('grouped',groups),
                      ('axis_coupling',cross),('correlation',corr),('hard',case),('advantages',advantages),('experts_flight',result)]:
        pd.DataFrame(rows).to_csv(RESULT/f'{name}.csv.gz',index=False)
    pd.concat(pairs).to_csv(RESULT/'window_errors.csv.gz',index=False)
    days,tot=summaries(pd.DataFrame(result));days.to_csv(RESULT/'experts_days.csv',index=False)
    tot.to_csv(RESULT/'experts_summary.csv',index=False)

if __name__=='__main__': main()
