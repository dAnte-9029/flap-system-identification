import json
import numpy as np
import pandas as pd
import torch
from scipy.fft import dct,idct

from common import (OUT, ORIGINAL, ROOT, AXES, LOCAL_AXES, INPUTS, groups, restore, load_data,
                    rollout, physical, full_scores, velocity_ned, event_features)


def phase_rows(bundle):
    phase=[];freq=[]
    for path,g in bundle['rows'].groupby('cache',sort=False):
        ix=g.origin_index.to_numpy()[:,None]+np.arange(1,51)
        with np.load(ROOT/path) as f:
            phase.append(f['phase_rad'][ix]);freq.append(f['state_features'][ix,11])
    return np.concatenate(phase),np.concatenate(freq).mean(1)


def bands(error, phase, bundle, name):
    """Parseval and partial projection on measured phase after low-frequency removal."""
    n=error.shape[1]
    f=np.arange(n)*.5
    co=dct(error.astype(float),axis=1,norm='ortho')
    basis=np.broadcast_to(idct(np.eye(n)[:4],axis=-1,norm='ortho').T,(len(error),n,4))
    harmonics=np.stack([np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase)],axis=-1)
    q,_=np.linalg.qr(np.concatenate((basis,harmonics),axis=-1))
    proj=q.transpose(0,2,1)@error
    parts={'total':(error**2).mean(1)}
    for label,mask in [('slow',f<2),('fund_band',(f>=2)&(f<6)),('second_band',(f>=6)&(f<11)),('high',f>=11)]:
        parts[label]=(co[:,mask]**2).sum(1)/n
    np.testing.assert_allclose(sum(parts[k] for k in ['slow','fund_band','second_band','high']),parts['total'],rtol=2e-6)
    parts['phase1']=(proj[:,4:6]**2).sum(1)/n
    parts['phase2']=(proj[:,6:8]**2).sum(1)/n
    return [dict(model=name,flight=flight,band=band,**dict(zip(AXES,val[ix].mean(0))))
            for flight,ix in groups(bundle) for band,val in parts.items()]


def modal(net,bundle,stats,z,amps,freq):
    A=np.eye(24)+net.drift.weight.detach().numpy().astype(float)
    B=net.input.weight.detach().numpy().astype(float)
    lam,V=np.linalg.eig(A); W=np.linalg.inv(V)
    co=z.numpy()@W.T
    scale=stats[1].numpy()
    h=bundle['x'][:,:26]
    z0=torch.cat((h[:,-1,:8],net.encode(h)),1).detach().numpy()
    co=co-(z0@W.T)[:,None]
    reconstructed=np.zeros((*z.shape[:2],8)); rows=[]; response=[]
    for j,l in enumerate(lam):
        if l.imag < -1e-10: continue
        pair=2 if l.imag>1e-10 else 1
        outvec=V[:8,j]*scale
        term=pair*np.real(co[:,:,j,None]*outvec)
        reconstructed+=term
        hz=abs(np.angle(l))/(2*np.pi*.02)
        desc=dict(mode=j,frequency_hz=hz,real=l.real,imag=l.imag,radius=abs(l),
                  decay_per_s=np.log(abs(l))/.02,period_gain=abs(l)**(1/(.02*hz)) if hz else np.nan)
        for flight,ix in groups(bundle):
            rms=np.sqrt((term[ix]**2).mean((0,1)))
            rows.append(dict(**desc,flight=flight,**dict(zip(LOCAL_AXES,rms))))
        for k,channel in enumerate(INPUTS):
            impulse=pair*np.real((l**np.arange(50))[:,None]*outvec*(W[j]@B[:,k])*amps[k]/stats[3][k].item())
            response.append(dict(**desc,channel=channel,**dict(zip(LOCAL_AXES,np.sqrt((impulse**2).mean(0))))))
    true=(z.numpy()[:,:,:8]-z0[:,None,:8])*scale
    err=float(abs(reconstructed-true).max())
    assert err<2e-4
    pd.DataFrame(rows).to_csv(OUT/'modes.csv',index=False)
    pd.DataFrame(response).to_csv(OUT/'modal_impulse.csv',index=False)
    return dict(reconstruction_max=err,eigenbasis_condition=np.linalg.cond(V),
                flap_hz_quantiles=np.quantile(freq,[0,.05,.5,.95,1]).tolist())


def main():
    torch.set_num_threads(1); OUT.mkdir(exist_ok=True)
    (train,v),s=load_data('local','cpu')
    phase,freq=phase_rows(v)
    amps=np.quantile(abs(event_features(train)[1]),.75,axis=0)
    raw=train['u'][:,26:].numpy()
    lo,hi=raw.min((0,1)),raw.max((0,1))
    u=v['future']; base=u[:,:1].expand_as(u)
    initial=v['u'][:,26].numpy()
    held=[];steps=[];spectral=[];checks={}
    reference=pd.read_csv(ORIGINAL/'per_flight.csv').query("frame=='local' and h==16 and cohort=='all' and mode=='logged'")
    for kind in ['autonomous','koopman','nonlinear','persistence']:
        if kind=='persistence':
            pred=np.broadcast_to(v['y'][:,25:26].numpy(),(len(u),50,8))
        else:
            net=restore(kind,s)
            z=rollout(net,v,u);pred=physical(z,s)
            facts=pd.DataFrame(full_scores(pred,v,kind,'logged'))
            ref=reference[reference.model==kind].set_index(['flight','horizon']).sort_index()
            replay=facts.set_index(['flight','horizon']).sort_index()
            diff=abs(ref[AXES]-replay[AXES]).max().max()
            assert diff<3e-6
            checks[kind+'_replay_max']=diff
            held.extend(facts.to_dict('records'))
        err=velocity_ned(pred-v['y'][:,26:].numpy(),v)
        spectral.extend(bands(err,phase,v,kind))
        if kind in ['persistence','autonomous']: continue
        basepred=physical(rollout(net,v,base),s)
        held.extend(full_scores(basepred,v,kind,'all_hold'))
        for j,c in enumerate(INPUTS):
            probe=u.clone()
            probe[:,:,j]=base[:,:,j]
            held.extend(full_scores(physical(rollout(net,v,probe),s),v,kind,c))
            support=((initial>=lo)&(initial<=hi)).all(1)&(initial[:,j]-amps[j]>=lo[j])&(initial[:,j]+amps[j]<=hi[j])
            for sign in [-1,1]:
                changed=base.clone();changed[:,:,j]+=amps[j]*sign/s[3][j]
                response=physical(rollout(net,v,changed),s)-basepred
                for flight,ix in groups(v):
                    for group,members in [('all',ix),('supported',ix[support[ix]])]:
                        if len(members)==0: continue
                        subset=response[members]
                        for stat,arr in [('mean',subset.mean(0)),('p10',np.quantile(subset,.1,axis=0)),
                                         ('p90',np.quantile(subset,.9,axis=0)),('positive_fraction',(subset>0).mean(0))]:
                            for k,row in enumerate(arr):
                                steps.append(dict(model=kind,flight=flight,channel=c,sign=sign,amplitude=amps[j]*sign,
                                                  sample=group,n=len(members),stat=stat,time=(k+1)*.02,
                                                  **dict(zip(LOCAL_AXES,row))))
        if kind=='koopman': checks.update(modal(net,v,s,z,amps,freq))
    pd.DataFrame(held).to_csv(OUT/'channel_hold.csv',index=False)
    pd.DataFrame(steps).to_csv(OUT/'step_profiles.csv.gz',index=False)
    pd.DataFrame(spectral).to_csv(OUT/'bands.csv',index=False)
    (OUT/'frozen_complete.json').write_text(json.dumps(checks,indent=2))


if __name__=='__main__':
    with torch.no_grad(): main()
