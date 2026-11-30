"""Train-only logistic event probes for fixed, causal, lead-specific information sets."""
import json
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit
from engine import RESULTS,OUT,V7,v7

CUT=json.loads((V7/'results/p_thresholds.json').read_text())
BINS=((0,10),(10,25),(25,50))


def average_precision_score(truth,score):
    order=np.argsort(-np.asarray(score),kind='stable')
    y=np.asarray(truth)[order]
    if not y.sum(): return np.nan
    s=np.asarray(score)[order]
    ends=np.r_[np.flatnonzero(np.diff(s)),len(s)-1]
    tp=np.cumsum(y)[ends]
    return np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/tp[-1]


def logistic(a,y):
    # The per-sample objective is logistic NLL plus ||w||^2/(2*C*n); bias is free.
    def objective(theta):
        w,bias=theta[:-1],theta[-1]
        z=a@w+bias
        n=len(y); penalty=10./n
        value=(np.logaddexp(0,z)-y*z).mean()+.5*penalty*(w@w)
        error=(expit(z)-y)/n
        return value,np.r_[a.T@error+penalty*w,error.sum()]
    result=minimize(objective,np.zeros(a.shape[1]+1),method='L-BFGS-B',jac=True,
                    options=dict(maxiter=700,gtol=1e-6,ftol=1e-10))
    if not result.success: raise RuntimeError(result.message)
    return result.x[:-1],result.x[-1]


def features(b,stats,encoder):
    x=b['x'][:,:26].numpy(); u=b['future'].numpy()
    y=x[:,-1,:8]; h=x[:,:,:10]
    osc=v7.prior.PhaseClock(stats)(b['x'][:,:26],b['future'],b['origin_phase_hz']).numpy()
    o=b['origin_phase_hz'].numpy()
    def repeat(a): return np.broadcast_to(a[:,None,:],(len(a),50,a.shape[-1]))
    t=np.tile(np.arange(1,51)[None,:,None]/50,(len(x),1,1))
    groups=[[t,repeat(y),repeat(y*y)]]
    motion=np.concatenate([h[:,::5,:].reshape(len(x),-1),h.mean(1),h.std(1),
                np.abs(np.diff(h[:,-11:],axis=1)).mean(1),np.max(np.abs(h[:,-11:]),axis=1)],1)
    groups.append([repeat(motion)])
    groups.append([repeat(x[:,::5,-3:].reshape(len(x),-1)),u,u-u[:,:1],
                   np.cumsum(u,axis=1)/np.arange(1,51)[None,:,None]])
    groups.append([repeat(np.c_[np.cos(o[:,0]),np.sin(o[:,0]),o[:,1]]),osc])
    groups.append([repeat(encoder.encode(b['x'][:,:26]).numpy())])
    return groups


def labels(b):
    p=b['y'][:,25:,5].numpy()
    return {'spike':np.abs(np.diff(p,axis=1))>=CUT['abs_grid_delta_p_rad_s'],
            'large':np.abs(p[:,1:])>=CUT['abs_p_rad_s']}


def units(prob,y,b,l,r,kind):
    score=prob.reshape(len(b['rows']),r-l)
    labels=y[:,l:r]
    fl=b['rows'].log_id.to_numpy()
    if kind=='window_any':
        return pd.DataFrame(dict(flight=fl,truth=labels.any(1),score=score.max(1)))
    lead=np.arange(l+1,r+1)
    t=b['rows'].origin_timestamp_us.to_numpy()[:,None]+lead[None,:]*20000
    frame=pd.DataFrame(dict(flight=np.repeat(fl,r-l),time=t.ravel(),truth=labels.ravel(),score=score.ravel(),
                            distance=np.tile(np.abs(lead-(l+r+1)/2),len(fl)),lead=np.tile(lead,len(fl))))
    if kind=='all_origins': return frame
    frame=frame.sort_values(['flight','time','distance','lead']).drop_duplicates(['flight','time'])
    if kind=='unique_grid': return frame
    # Each run of adjacent positive physical grid labels contributes one event. Each negative
    # timestamp is one opportunity for a false alarm. Score is the maximum inside a positive event.
    new=((frame.time.diff()!=20000)|(frame.flight!=frame.flight.shift())|
         ~frame.truth|~frame.truth.shift(fill_value=False))
    return frame.groupby(new.cumsum(),sort=False).agg(flight=('flight','first'),truth=('truth','first'),
                                                       score=('score','max')).reset_index(drop=True)


def score_rows(fr,threshold,prior_rate,meta):
    rows=[]
    for flight,g in list(fr.groupby('flight'))+[('pooled',fr)]:
        y=g.truth.to_numpy(); pred=g.score.to_numpy()>=threshold
        tp=np.sum(y&pred); fp=np.sum(~y&pred)
        rows.append(dict(meta,flight=flight,units=len(g),positives=y.sum(),threshold=threshold,
              train_event_rate=prior_rate,validation_rate=y.mean(),ap=average_precision_score(y,g.score),
              recall=tp/max(1,y.sum()),precision=tp/max(1,pred.sum()),fpr=fp/max(1,(~y).sum()),
              tp=tp,fp=fp))
    return rows


def alarms(frame,threshold,meta):
    # Each contiguous positive episode is matched by at most one ranked probability peak.
    peaks=[]; counts={}
    for flight,g in frame.groupby('flight'):
        s=g.score.to_numpy()
        y=g.truth.to_numpy()
        start=np.r_[True,np.diff(g.time)!=20000]
        stop=np.r_[start[1:],True]
        new_event=y&(start|~np.r_[False,y[:-1]])
        event=np.cumsum(new_event)
        maximum=(start|(s>np.r_[-np.inf,s[:-1]]))&(stop|(s>=np.r_[s[1:],-np.inf]))
        hit=pd.DataFrame(dict(flight=flight,score=s[maximum],event=np.where(y[maximum],event[maximum],-1)))
        peaks.append(hit)
        counts[flight]=(new_event.sum(),(~y).sum(),len(y))
    result=[]
    combined=pd.concat(peaks,ignore_index=True)
    for flight,g in list(combined.groupby('flight'))+[('pooled',combined)]:
        num,negative,all_grid=np.sum(list(counts.values()),axis=0) if flight=='pooled' else counts[flight]
        g=g.sort_values('score',ascending=False,kind='stable')
        hit=((g.event>=0)&~g.duplicated(['flight','event'])).to_numpy()
        alarm=g.score.to_numpy()>=threshold
        correct=(hit&alarm).sum()
        precision=np.cumsum(hit)/np.arange(1,len(hit)+1)
        result.append(dict(meta,flight=flight,true_events=num,grid_points=all_grid,threshold=threshold,
                           ap=precision[hit].sum()/max(1,num),recall=correct/max(1,num),
                           precision=correct/max(1,alarm.sum()),alarms=alarm.sum(),matched=correct,
                           negative_grid_fpr=np.sum(alarm&(g.event.to_numpy()<0))/max(1,negative)))
    return result


@torch.inference_mode()
def main():
    bundles,s=v7.prior.load_split('cpu')
    ys=[labels(b) for b in bundles]
    results=[]; peak_results=[]; models={}
    for seed in (17,23,42):
        enc=v7.restore('AngTanh',seed,3200,s)[0]
        fs=[features(b,s,enc) for b in bundles]
        for level,name in enumerate(('state','history','controls','phase','hidden','hidden_only')):
            if seed!=17 and name not in ('hidden','hidden_only'): continue
            # Hidden is added to the full causal set, isolating its incremental information.
            for l,r in BINS:
                a,b=[np.concatenate([x[:,l:r] for group in ([[f[0][0]],f[-1]] if name=='hidden_only' else f[:level+1]) for x in group],axis=2)
                       .reshape(len(by['spike'])*(r-l),-1).astype(float) for f,by in zip(fs,ys)]
                mean,sd=a.mean(0),a.std(0).clip(1e-6)
                a=(a-mean)/sd; b=(b-mean)/sd
                for target in ('spike','large'):
                    y=ys[0][target][:,l:r].ravel()
                    w,bias=logistic(a,y)
                    key=f'{name}_{seed}_{l+1}_{r}_{target}'
                    models.update({key+'_mean':mean,key+'_scale':sd,key+'_coef':w,key+'_bias':bias})
                    prob=[expit(data@w+bias) for data in (a,b)]
                    for unit in ('all_origins','unique_grid','event','window_any'):
                        tr,va=[units(p,yy[target],bu,l,r,unit) for p,yy,bu in zip(prob,ys,bundles)]
                        threshold=np.quantile(tr.loc[~tr.truth,'score'],.95,method='higher')
                        meta=dict(features=name,seed=seed,first_step=l+1,last_step=r,target=target,unit=unit)
                        results.extend(score_rows(va,threshold,tr.truth.mean(),meta))
                        if unit=='unique_grid' and target=='spike':
                            peak_results.extend(alarms(va,threshold,meta))
                        if name=='state':
                            # Constant training prevalence, no alarm at a 5% training false-positive budget.
                            results.extend(score_rows(va.assign(score=tr.truth.mean()),1.,tr.truth.mean(),
                                                      dict(meta,features='prevalence')))
    pd.DataFrame(results).to_csv(RESULTS/'event_metrics.csv',index=False)
    pd.DataFrame(peak_results).to_csv(RESULTS/'event_alarms.csv',index=False)
    np.savez_compressed(OUT/'weights/event_probes.npz',**models)


if __name__=='__main__':
    torch.set_num_threads(1)
    main()
