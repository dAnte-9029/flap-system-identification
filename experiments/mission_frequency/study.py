from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
from scipy.fft import dct
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from pyulog import ULog

HERE=Path(__file__).resolve().parent
V3=HERE.parent/'mission_phase_diagnostic'
sys.path.insert(0,str(V3))
from run import ROOT, TIME, load_net, load_data, observations, cs, z0, decode, groups, physical, rollout, event_features

OUT=HERE/'results'
V3_LOCAL=ROOT/'.worktrees/mission-koopman-v3/experiments/mission_phase_diagnostic/results'
DT=.02
DELAYS=(0,5,15)


def load_windows(bundle):
    command=[]; freq=[]; phases=[]
    for cache,g in bundle['rows'].groupby('cache',sort=False):
        with np.load(ROOT/cache) as f:
            ix=g.origin_index.to_numpy()[:,None]+np.arange(-25,51)
            freq.append(f['state_features'][ix,11])
            command.append(f['references'][ix][:,:,[1,3]])
            phases.append(f['phase_rad'][ix[:,25:]])
    return [np.concatenate(x).astype(float) for x in (command,freq,phases)]


def segments_and_audit(bundle,part):
    runs=[];audit=[]
    for path,g in bundle['rows'].groupby('cache',sort=False):
        flight=g.log_id.iloc[0]
        with np.load(ROOT/path) as f:
            f_hz=f['state_features'][:,11]
            commands=f['references'][:,[1,3]]
            used=np.unique(g.origin_index.to_numpy()[:,None]+np.arange(-25,51))
            topics=['wing_phase','vehicle_attitude_setpoint']
            ulg=ULog(str(Path('/home/zn/QgcLogs')/flight),message_name_filter_list=topics)
            for topic in topics:
                raw=ulg.get_dataset(topic).data
                t=raw['timestamp'].astype(np.int64)
                ts=raw.get('timestamp_sample',t).astype(np.int64)
                effective=np.maximum(t,ts)
                assert np.all(np.diff(effective)>=0)
                times=f['timestamp_us'][used]
                j=np.searchsorted(effective,times,side='right')-1
                assert j.min()>=0 and (times>=effective[j]).all()
                age=(times-np.minimum(t[j],ts[j]))/1e3
                if topic=='wing_phase':
                    diff=np.abs(raw['phase_rad'][j]-f['phase_rad'][used]).max()
                    np.testing.assert_array_equal(raw['flap_frequency_hz'][j],f_hz[used])
                else:
                    q=np.stack([raw[f'q_d[{k}]'][j] for k in range(4)],axis=1).astype(float)
                    q/=np.linalg.norm(q,axis=1)[:,None]
                    w,x,y,z=q.T
                    pitch=np.arcsin(np.clip(2*(w*y-x*z),-1,1))
                    diff=np.max(abs(pitch-commands[used,0]))
                    np.testing.assert_array_equal(raw['thrust_body[0]'][j],commands[used,1])
                assert diff<1e-6
                audit.append(dict(split=part,flight=flight,topic=topic,unique_rows=len(used),
                                  independent_sample_clock='timestamp_sample' in raw,
                                  p50_age_ms=np.median(age),p95_age_ms=np.quantile(age,.95),max_age_ms=age.max(),max_diff_rad=diff))
            for _,seg in g.groupby('segment_id'):
                ids=np.unique(seg.origin_index.to_numpy()[:,None]+np.arange(-25,51))
                for ix in np.split(ids,np.where(np.diff(ids)!=1)[0]+1):
                    if len(ix)>112:
                        runs.append((flight,np.column_stack((commands[ix],f_hz[ix]))))
    return runs,audit


def lag_stats(runs,part):
    rows=[]
    for flight in sorted({f for f,_ in runs}):
        series=[a for f,a in runs if f==flight]
        for form in ['level','change']:
            tapes=[]
            for a in series:
                if form=='change':
                    avg=np.column_stack([np.convolve(x,np.ones(5)/5,'valid') for x in a.T])
                    a=avg[5:]-avg[:-5]
                tapes.append(a)
            for lag in range(-50,51):
                cov=np.zeros(2); xx=np.zeros(2); yy=0.; n=0
                for a in tapes:
                    t=np.arange(50,len(a)-50)
                    x=a[t,:2]; y=a[t+lag,2]
                    x=x-x.mean(0); y=y-y.mean()
                    cov+=x.T@y;xx+=(x*x).sum(0);yy+=y@y;n+=len(t)
                for name,value in zip(['pitch','thrust'],cov/np.sqrt(xx*yy)):
                    rows.append(dict(split=part,flight=flight,form=form,lag_s=lag*DT,input=name,r=value,n=n))
    return rows


def design(tape,channels):
    return np.stack([tape[:,25-delay:75-delay,j] for j in channels for delay in DELAYS],axis=2) if channels else np.empty((*tape[:,25:75,0].shape,0))


def filtered(x,p):
    return lfilter([1-p],[1,-p],x,axis=1)


def fit_frequency(x,f,weights):
    f0=f[:,25:26]; target=f[:,26:]; center=x.mean((0,1)); scale=x.std((0,1)).clip(1e-8)
    features=np.concatenate((np.ones((*x.shape[:2],1)),(x-center)/scale),axis=2)
    def solve(p,details=False):
        mat=filtered(features,p)
        y=target-f0*p**np.arange(1,51)
        design=(mat*weights[:,None,None]).reshape(-1,mat.shape[-1])
        coef=np.linalg.lstsq(design,(y*weights[:,None]).ravel(),rcond=None)[0]
        loss=np.mean(((mat@coef-y)*weights[:,None])**2)
        return (coef,loss) if details else loss
    opt=minimize_scalar(solve,bounds=(0,.999),method='bounded',options={'xatol':1e-6})
    assert opt.success
    p=opt.x
    coef,loss=solve(p,True)
    return dict(p=p,coef=coef.tolist(),center=center.tolist(),scale=scale.tolist(),train_mse=loss)


def predict(model,x,f0):
    p=model['p']
    features=np.concatenate((np.ones((*x.shape[:2],1)),(x-model['center'])/np.array(model['scale'])),axis=2)
    return f0[:,None]*p**np.arange(1,51)+filtered(features@model['coef'],p)


def integrate(rate,f0):
    prev=np.column_stack((f0,rate[:,:-1]))
    return 2*np.pi*DT*np.cumsum((rate+prev)/2,axis=1)


def score(case,phase,residual,actual,ab,flight_groups,seed,step):
    err=residual-cs(2*phase)@ab
    band=(dct(err,axis=1,norm='ortho')[:,12:22]**2).sum(1)/50
    angular=abs(np.angle(np.exp(2j*(phase-actual))))*180/np.pi
    out=[]
    for flight,ix in flight_groups:
        r=dict(case=case,seed=seed,step=step,flight=flight,
               q_rmse=np.mean(err[ix]**2)**.5,band_mse=band[ix].mean(),phase2_mae=angular[ix].mean())
        for k in (9,24,49):
            r[f'q_{k+1}']=np.mean(err[ix,k]**2)**.5
            r[f'phase2_{k+1}']=angular[ix,k].mean()
        out.append(r)
    return out


def pitch_paths(net,amplitude,stats,kind,seed,step):
    A=np.eye(net.drift.out_features)+net.drift.weight.numpy().astype(float)
    B=net.input.weight[:,1].numpy().astype(float)*amplitude/stats[3][1].item()
    sy=stats[1][1].item()*180/np.pi
    yonly=np.zeros(8); by=np.zeros(len(A)); bh=by.copy(); unit=np.zeros(len(A))
    dy=np.r_[B[:8],np.zeros(len(A)-8)]
    dh=B-dy
    rows=[]
    for k in range(50):
        last_y=(A[1,:8]@unit[:8])*sy
        last_h=(A[1,8:]@unit[8:])*sy
        by=A@by+dy;bh=A@bh+dh
        yonly=A[:8,:8]@yonly+B[:8];unit=A@unit+B
        np.testing.assert_allclose(by+bh,unit,atol=1e-11)
        np.testing.assert_allclose(unit[1]*sy,last_y+last_h+B[1]*sy,atol=1e-10)
        rows.append(dict(model=kind,seed=seed,step=step,k=k+1,total=unit[1]*sy,
                         only_physical=yonly[1]*sy,from_By_via_h=(by[1]-yonly[1])*sy,from_Bh=bh[1]*sy,
                         last_physical=last_y,last_hidden=last_h,direct=B[1]*sy))
    return rows


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    (tr,v),stats=load_data('local','cpu')
    audit=[];lag=[]
    for bundle,part in [(tr,'train'),(v,'validation')]:
        runs,checks=segments_and_audit(bundle,part)
        audit+=checks;lag+=lag_stats(runs,part)
    pd.DataFrame(audit).to_csv(OUT/'timing.csv',index=False)
    pd.DataFrame(lag).to_csv(OUT/'lags.csv',index=False)
    ut,ft,_=load_windows(tr)
    u,f,phi=load_windows(v)
    phi0=phi[:,:1]; true=phi[:,1:]
    mean=(np.unwrap(phi,axis=1)[:,-1:]-phi0)/(2*np.pi)
    vg=groups(v); freqrows=[]; qrows=[]; pathrows=[]; models={}
    rates={'C1':f[:,:26].mean(1,keepdims=True)+np.zeros((1,50)),'Last':np.repeat(f[:,25:26],50,axis=1),
           'C2':np.broadcast_to(mean,true.shape),'logged_f_oracle':f[:,26:]}
    phases={name:phi0+2*np.pi*rate*TIME for name,rate in rates.items() if name!='logged_f_oracle'}
    phases['D']=true
    phases['logged_f_oracle']=phi0+integrate(rates['logged_f_oracle'],f[:,25])
    assert np.max(np.abs(np.angle(np.exp(1j*(phases['C2'][:,-1]-true[:,-1])))))<1e-10
    weights=np.zeros(len(ut))
    for _,ix in groups(tr): weights[ix]=np.sqrt(len(ut)/(len(groups(tr))*len(ix)))
    for name,ch in [('history',[]),('pitch',[0]),('thrust',[1]),('both',[0,1])]:
        model=fit_frequency(design(ut,ch),ft,weights); models[name]=model
        rate=predict(model,design(u,ch),f[:,25])
        rates[name]=rate; phases[name]=phi0+integrate(rate,f[:,25])
        if name=='both':
            held=u.copy();held[:,26:]=held[:,25:26]
            rh=predict(model,design(held,ch),f[:,25])
            rates['held']=rh;phases['held']=phi0+integrate(rh,f[:,25])
            delta=integrate(rate,f[:,25])[:,-1:]/(2*np.pi)
            rates['flat_plan']=np.broadcast_to(delta,true.shape)
            phases['flat_plan']=phi0+2*np.pi*TIME*delta
            np.testing.assert_allclose(phases['both'][:,-1],phases['flat_plan'][:,-1],atol=1e-10)
            future=u.copy();future[:,35:]+=1
            np.testing.assert_array_equal(predict(model,design(future,ch),f[:,25])[:,:10],rate[:,:10])
    (OUT/'frequency_models.json').write_text(json.dumps(models,indent=2))
    for name,rate in rates.items():
        predicted_mean=(phases[name][:,-1:]-phi0)/(2*np.pi)
        for flight,ix in vg:
            freqrows.append(dict(case=name,flight=flight,logged_frequency_rmse=np.mean((rate[ix]-f[ix,26:])**2)**.5,
                                 mean_frequency_rmse=np.mean((predicted_mean[ix]-mean[ix])**2)**.5,
                                 frequency_min=rate[ix].min(),frequency_max=rate[ix].max()))
    pd.DataFrame(freqrows).to_csv(OUT/'frequency.csv',index=False)
    amp=np.quantile(abs(event_features(tr)[1]),.75,axis=0)[1]
    coefficients=pd.read_csv(V3/'results/coefficients.csv').set_index(['seed','step'])
    for seed in (17,23,42):
        for step in (1600,3200):
            for kind in ['koopman','no_consistency','no_hidden']:
                net=load_net(kind,seed,step,stats)
                pathrows+=pitch_paths(net,amp,stats,kind,seed,step)
                if kind!='koopman': continue
                y=physical(rollout(net,v,v['future']),stats)[:,:,6]
                residual=(v['y'][:,26:,6].numpy()-y).astype(float)
                ab=coefficients.loc[(seed,step),['a','b']].to_numpy()
                with np.load(V3_LOCAL/f'phase_head_{seed}_{step}.npz') as head:
                    fhat=decode(z0(net,v),head)[:,2:3]
                phases['C']=phi0+2*np.pi*fhat*TIME
                for name,phase in phases.items():
                    qrows+=score(name,phase,residual,true,ab,vg,seed,step)
    qs=pd.DataFrame(qrows)
    qs.to_csv(OUT/'q_metrics.csv',index=False)
    paths=pd.DataFrame(pathrows)
    paths.to_csv(OUT/'pitch_paths.csv',index=False)
    key=['seed','step','case','flight']
    old=pd.read_csv(V3/'results/q_metrics.csv').query("case in ['C','D']").set_index(key).sort_index()
    new=qs.query("case in ['C','D']").set_index(key).sort_index()
    np.testing.assert_allclose(old.rmse,new.q_rmse,atol=3e-7)
    oldpaths=pd.read_csv(V3/'results/all_step_seed_means.csv').query("channel=='pitch_sp' and model!='nonlinear'").copy()
    oldpaths['k']=np.rint(oldpaths.time/DT).astype(int)
    match=oldpaths.merge(paths,on=['seed','step','k','model'],validate='one_to_one')
    assert len(match)==54
    np.testing.assert_allclose(match.total,match.display_response,atol=.0001)
    print('C/D and 54 original steps reproduced')


if __name__=='__main__': main()
