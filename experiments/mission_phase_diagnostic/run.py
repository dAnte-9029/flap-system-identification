"""Frozen Mission phase correction, phase probes and ablation step responses."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.fft import dct

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'mission_koopman_round2'
sys.path.insert(0, str(PREVIOUS))
from common import ROOT, INPUTS, LOCAL_AXES, load_data, groups, physical, rollout, event_features
from supplemental import make

WEIGHTS = ROOT / '.worktrees/mission-koopman-v2/experiments/mission_koopman_round2/results/weights'
OUT = HERE / 'results'
TIME = np.arange(1,51)*.02


def load_net(kind, seed, step, stats):
    ck = torch.load(WEIGHTS/f'{kind}_{seed}_{step}.pt',weights_only=True,map_location='cpu')
    assert (ck['kind'],ck['seed'],ck['steps'])==(kind,seed,step)
    for a,b in zip(stats,ck['stats']):
        torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
    m=make(kind)
    m.load_state_dict(ck['model'])
    return m.eval()


def observations(bundle):
    phases=[]; rates=[]
    for path,rows in bundle['rows'].groupby('cache',sort=False):
        i=rows.origin_index.to_numpy()[:,None]
        with np.load(ROOT/path) as f:
            phases.append(f['phase_rad'][i+np.arange(51)])
            rates.append(f['state_features'][i+np.arange(-25,1),11].mean(1))
    return np.concatenate(phases).astype(float),np.concatenate(rates).astype(float)


def cs(phi):
    return np.stack((np.cos(phi),np.sin(phi)),axis=-1)


def fit(x,y):
    x=np.asarray(x,dtype=float)
    mean=x.mean(0)
    scale=x.std(0).clip(1e-8)
    intercept=y.mean(0)
    w=np.linalg.lstsq((x-mean)/scale,y-intercept,rcond=1e-6)[0]
    return dict(mean=mean,scale=scale,bias=intercept,weight=w)


def decode(x,params):
    return (x-params['mean'])/params['scale']@params['weight']+params['bias']


def z0(net,bundle):
    x=bundle['x'][:,:26]
    return torch.cat((x[:,-1,:8],net.encode(x)),dim=1).numpy()


def probe(row, train, val, phi_t, phi_v, ztrain, zval, z0train, drive, out):
    for harmonic in (1,2):
        y0=cs(harmonic*phi_t[:,0])
        fixed=fit(z0train,y0)
        for k in range(50):
            ytrain=cs(harmonic*phi_t[:,k+1])
            target=cs(harmonic*phi_v[:,k+1])
            refit=fit(ztrain[:,k],ytrain)
            denom_mean=y0.mean(0)
            for method,params in [('fixed',fixed),('horizon',refit)]:
                decoded=decode(zval[:,k],params)
                for flight,ix in groups(val):
                    mse=np.square(decoded[ix]-target[ix]).sum()
                    ref=np.square(target[ix]-denom_mean).sum()
                    out.append(dict(**row,flight=flight,drive=drive,k=k+1,harmonic=harmonic,
                                    method=method,r2=1-mse/ref))


def phase_job(seed,step,train,val,stats,obs,rows,probes,coef,direct):
    row=dict(seed=seed,step=step)
    net=load_net('koopman',seed,step,stats)
    zt,zv=z0(net,train),z0(net,val)
    (pt,ft),(pv,fv)=obs
    head=fit(zt,np.column_stack((cs(pt[:,0]),ft)))
    d=decode(zv,head)
    origin=np.arctan2(d[:,1],d[:,0])
    rate=d[:,2]
    lag=2*np.pi*rate[:,None]*TIME
    path={'B':origin[:,None]+lag,'C':pv[:,:1]+lag,'D':pv[:,1:]}
    outs=[]
    for drive in ('logged','hold'):
        series=[]
        for bundle in (train,val):
            u=bundle['future']
            if drive=='hold':
                u=u[:,:1].expand_as(u)
            series.append(rollout(net,bundle,u).numpy())
        if drive=='logged': outs=series
        probe(row,train,val,pt,pv,*series,zt,drive,probes)
    residual=[]
    for bundle,pred in zip((train,val),outs):
        measured=bundle['y'][:,26:,6].numpy()
        predicted=pred[:,:,6]*stats[1][6].item()+stats[0][6].item()
        residual.append((measured-predicted).astype(float))
    # One pair trained on all train windows and times, using measured train phase.
    X=cs(2*pt[:,1:]).reshape(-1,2)
    ab=np.linalg.lstsq(X,residual[0].ravel(),rcond=None)[0]
    coef.append(dict(**row,a=ab[0],b=ab[1]))
    np.savez(OUT/f'phase_head_{seed}_{step}.npz',ab=ab,**head)
    for flight,ix in groups(val):
        origin_error=np.angle(np.exp(1j*(origin[ix]-pv[ix,0])))
        future_rate=(np.unwrap(pv[ix],axis=1)[:,-1]-pv[ix,0])/(2*np.pi)
        direct.append(dict(**row,flight=flight,origin_mae_deg=np.rad2deg(abs(origin_error)).mean(),
                           history_rate_rmse=np.sqrt(np.mean((rate[ix]-fv[ix])**2)),
                           future_rate_rmse=np.sqrt(np.mean((rate[ix]-future_rate)**2)),
                           rate_min=rate[ix].min(),rate_max=rate[ix].max()))
    for case in 'ABCD':
        err=residual[1] if case=='A' else residual[1]-cs(2*path[case])@ab
        spectral=dct(err,axis=1,norm='ortho')
        mse_band=(spectral[:,12:22]**2).sum(1)/50
        for flight,ix in groups(val):
            e=err[ix]
            metrics=dict(rmse=np.sqrt((e**2).mean()),band_mse=mse_band[ix].mean(),
                         band_rms=np.sqrt(mse_band[ix].mean()))
            for k in (9,24,49):
                metrics[f'rmse_{k+1}']=np.sqrt((e[:,k]**2).mean())
                if case!='A':
                    angle=2*(path[case][ix,k]-pv[ix,k+1])
                    metrics[f'phase2_mae_deg_{k+1}']=np.rad2deg(abs(np.angle(np.exp(1j*angle)))).mean()
            rows.append(dict(**row,flight=flight,n=len(ix),case=case,**metrics))


def ablation_steps(train,val,stats):
    amps=np.quantile(abs(event_features(train)[1]),.75,axis=0)
    raw=train['u'][:,26:].numpy()
    lo,hi=raw.min((0,1)),raw.max((0,1))
    initial=val['u'][:,26].numpy()
    u=val['future']
    base=u[:,:1].expand_as(u)
    records=[]
    for kind in ('no_hidden','no_consistency'):
        for seed in (17,23,42):
            for step in (1600,3200):
                net=load_net(kind,seed,step,stats)
                ref=physical(rollout(net,val,base),stats)
                A=(torch.eye(net.drift.out_features)+net.drift.weight).double()
                for j,c in enumerate(INPUTS):
                    support=((initial>=lo)&(initial<=hi)).all(1)&(initial[:,j]-amps[j]>=lo[j])&(initial[:,j]+amps[j]<=hi[j])
                    for sign in (-1,1):
                        shift=sign*amps[j]/stats[3][j].item()
                        cmds=base.clone()
                        cmds[:,:,j]+=shift
                        y=physical(rollout(net,val,cmds),stats)-ref
                        z=torch.zeros(len(A),dtype=torch.float64)
                        exact=[]
                        for k in range(50):
                            z=A@z+net.input.weight[:,j].double()*shift
                            exact.append(z[:8]*stats[1])
                        np.testing.assert_allclose(np.abs(y-np.stack(exact)[None]).max(),0,atol=5e-5)
                        for flight,ix in groups(val):
                            members=ix[support[ix]]
                            for k,avg in enumerate(y[members].mean(0)):
                                records.append(dict(model=kind,seed=seed,step=step,flight=flight,n=len(members),
                                      channel=c,sign=sign,k=k+1,amplitude=sign*amps[j],**dict(zip(LOCAL_AXES,avg))))
    return pd.DataFrame(records)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=False)
    (train,val),stats=load_data('local','cpu')
    obs=list(map(observations,(train,val)))
    rows=[]; probes=[]; coef=[]; direct=[]
    for seed in (17,23,42):
        for step in (1600,3200):
            phase_job(seed,step,train,val,stats,obs,rows,probes,coef,direct)
    for name,data in [('q_metrics',rows),('phase_probes',probes),('coefficients',coef),('origin_frequency',direct)]:
        pd.DataFrame(data).to_csv(OUT/f'{name}.csv',index=False)
    ablation_steps(train,val,stats).to_csv(OUT/'ablation_steps.csv.gz',index=False)


if __name__=='__main__':
    main()
