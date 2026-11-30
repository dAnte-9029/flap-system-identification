"""Window-paired physical waveform, kinematic and Oracle diagnostics."""
from train_history import HERE, array, roster, SEEDS
from metrics import AXES, score,summaries
import numpy as np
import pandas as pd
import torch

OUT=HERE/'results'
def rms(x,axis=None):
    return np.sqrt(np.mean(x*x,axis=axis,dtype='f8'))

def derivative(y):
    phi,theta=y[...,0],y[...,1]
    p,q,r=y[...,5],y[...,6],y[...,7]
    return np.stack([p+(q*np.sin(phi)+r*np.cos(phi))*np.tan(theta),q*np.cos(phi)-r*np.sin(phi)],-1)

def closure(path,k):
    rates=derivative(path)
    integ=np.concatenate([np.zeros_like(rates[:,:1]),np.cumsum(.01*(rates[:,:-1]+rates[:,1:]),axis=1)],1)
    ang=np.unwrap(path[:,:,:2],axis=1)
    delta=ang[:,k:]-ang[:,:-k]
    return delta-(integ[:,k:]-integ[:,:-k])

def oracle(pred,obs):
    # All shifts evaluated on exactly the same 40 interior samples.
    y=obs[:,5:-5]
    x=pred[:,5:-5]
    m=lambda a:a.mean(1)
    bias=m(y-x)
    xm=x.mean(1,keepdims=True)
    def scale(a):
        ac=a-a.mean(1,keepdims=True)
        return (m((y-a.mean(1,keepdims=True))*ac)/np.maximum(m(ac**2),1e-12)).clip(0,None)
    def scaled(a,g):
        return a.mean(1,keepdims=True)+g[:,None]*(a-a.mean(1,keepdims=True))
    gains=[];errs=[];joint=[]
    for shift in range(-5,6):
        a=pred[:,5+shift:45+shift]
        g=scale(a)
        gains.append(g)
        errs.append(m((a-y)**2))
        joint.append(m((scaled(a,g)-y)**2))
    best=np.argmin(joint,axis=0)
    return dict(raw=m((x-y)**2),bias=m((x+bias[:,None]-y)**2),gain=joint[5],shift=np.min(errs,0),joint=np.min(joint,0)),dict(bias=bias,gain=gains[5],shift=np.argmin(errs,0)-5,joint_gain=np.asarray(gains)[best,np.arange(len(best))],joint_shift=best-5)

def main():
    frame=roster('dev')
    ix=frame.query("scope=='new_mission'").index.to_numpy()
    raw=array('dev_y')[ix]
    y=raw[:,26:]
    head=array('dev_head')[ix]
    u=array('dev_u')[ix]
    rows=[]; kin=[]; ora=[]; strata=[]; leads=[]; scores=[]
    for seed in SEEDS:
        p=array('dev_HistorySkip_'+str(seed))[ix]
        base=array('dev_P0_'+str(seed))[ix]
        for scope in ('new_mission','G0'):
            fr=frame[frame.scope==scope]
            for name in ('HistorySkip','P0'):
                scores.extend(dict(scope=scope,**v) for v in score(array(f'dev_{name}_{seed}')[fr.index],'dev',fr,name,seed))
        e=p-y; eb=base-y
        ck=torch.load(HERE.parent/'mission_output'/'weights'/f'HistorySkip_{seed}.pt',map_location='cpu',weights_only=False)
        st=ck['stats']; hist=np.concatenate([(raw[:,:26]-st['ym'])/st['ys'],head,(u[:,:26]-st['um'])/st['us']],-1)[:,[0,10,20,24]].reshape(len(ix),52)
        w=ck['network']['readout.weight'].numpy()
        direct=((hist@w[:,:52].T)[:,None]+(hist@w[:,52:].T)[:,None]*np.arange(1,51)[None,:,None]/50+ck['network']['readout.bias'].numpy())*st['ys'][2:5]
        for j,axis in enumerate(AXES):
            x=p[:,:,j];t=y[:,:,j]
            for k in range(50):
                leads.append(dict(seed=seed,axis=axis,k=k+1,rmse=rms(e[:,k,j]),bias=e[:,k,j].mean(),p0_rmse=rms(eb[:,k,j]),p0_bias=eb[:,k,j].mean(),direct_rms=rms(direct[:,k,j-2]) if 2<=j<5 else 0,body_mean=(x[:,k]-direct[:,k,j-2]).mean() if 2<=j<5 else x[:,k].mean(),branch_off_rmse=rms(e[:,k,j]-direct[:,k,j-2]) if 2<=j<5 else rms(e[:,k,j]),direct_mean=direct[:,k,j-2].mean() if 2<=j<5 else 0))
            for name,pr in [('V1',x),('P0',base[:,:,j])]:
                err=pr-t
                spec=abs(np.fft.rfft(err,axis=1))**2
                spec[:,1:-1]*=2
                dx=np.diff(pr,axis=1);dy=np.diff(t,axis=1)
                rows.append(dict(seed=seed,axis=axis,model=name,rmse=rms(err),bias=err.mean(),trend_rmse=rms(err[:,-1]-err[:,0]),peak=(pr.max(1)-t.max(1)).mean(),valley=(pr.min(1)-t.min(1)).mean(),range_bias=(np.ptp(pr,axis=1)-np.ptp(t,axis=1)).mean(),slope_rmse=rms(dx-dy)/.02,max_time_mae=.02*np.mean(abs(pr.argmax(1)-t.argmax(1))),min_time_mae=.02*np.mean(abs(pr.argmin(1)-t.argmin(1))),direction_error=np.mean((dx*dy)<0),signed_rate_error=np.mean(pr*t<0),dc=spec[:,0].sum()/spec.sum(),hz1_4=spec[:,1:5].sum()/spec.sum(),hz5_12=spec[:,5:13].sum()/spec.sum(),hz13_25=spec[:,13:].sum()/spec.sum()))
        for key,feature in [('speed',np.linalg.norm(raw[:,25,2:5],axis=1)),('maneuver',rms(raw[:,:26,5:],axis=(1,2))),('control_activity',rms(np.diff(u[:,26:],axis=1),axis=(1,2))),('p0_hard',rms(eb[:,:,2:4],axis=(1,2)))]:
            high=feature>=np.quantile(feature,.8)
            for label,mask in [('top20',high),('lower80',~high)]:
                strata.append(dict(seed=seed,axis='horizontal',variable=key,level=label,n=mask.sum(),v1=rms(e[mask,:,2:4]),p0=rms(eb[mask,:,2:4]),energy_share=(e[mask,:,2:4]**2).sum()/(e[:,:,2:4]**2).sum()))
        for j in (5,6,7):
            magnitude=np.ptp(y[:,:,j],axis=1)
            jerk=abs(np.diff(y[:,:,j],axis=1)).max(1)
            transient=jerk>=np.quantile(jerk,.9)
            large=(magnitude>=np.quantile(magnitude,.8))&~transient
            for label,m in [('transient',transient),('large',large),('ordinary',~(transient|large))]:
                strata.append(dict(seed=seed,axis=AXES[j],variable='movement',level=label,n=m.sum(),v1=rms(e[m,:,j]),p0=rms(eb[m,:,j]),energy_share=(e[m,:,j]**2).sum()/(e[:,:,j]**2).sum()))
        er,_=oracle(p[:,:,5],y[:,:,5])
        for key,val in er.items():
            ora.append(dict(seed=seed,method=key,rmse=np.sqrt(val.mean())))
        path=np.concatenate([raw[:,25:26],p],1)
        for k in (1,5,10,25,50):
            a=closure(raw[:,25:],k); b=closure(path,k)
            for j in (0,1):
                kin.append(dict(seed=seed,k=k,axis=AXES[j],real=rms(a[:,:,j]),pred=rms(b[:,:,j]),corr_slow_rate=np.corrcoef(e[:,:,5+j].mean(1),e[:,-1,j])[0,1]))
    for name,records in [('waveform',rows),('closure',kin),('oracle',ora),('strata',strata),('leads',leads),('baseline',scores)]:
        pd.DataFrame(records).to_csv(OUT/(name+'.csv.gz'),index=False)
    print(pd.DataFrame(rows).query("model=='V1'").groupby('axis')[['rmse','range_bias','dc','hz1_4','hz5_12','hz13_25']].mean())
    print(pd.DataFrame(kin).groupby(['k','axis'])[['real','pred','corr_slow_rate']].mean())
    print(pd.DataFrame(ora).groupby('method').rmse.mean())
    print(summaries(pd.DataFrame(scores).query("scope=='new_mission'"))[1].query("horizon=='wave'"))
if __name__=='__main__': main()
