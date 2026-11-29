"""Frozen roll-rate diagnostics. Only this offline diagnostic reads future measured phase."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from scipy.fft import dct

from dynamics import CFG, RESULT, load_predictor, prior
from eval_phase import SPECTRAL_BANDS, run_windows
from common import groups


def phase_bank(bundle,clock):
    h=bundle['x'][:,:26]
    xi=clock(h,bundle['future'],bundle['origin_phase_hz']).double().numpy()
    phi_pred=np.arctan2(xi[:,:,1],xi[:,:,0])
    measured=[]
    for cache,rows in bundle['rows'].groupby('cache',sort=False):
        with np.load(prior.ROOT/cache) as f:
            measured.append(f['phase_rad'][rows.origin_index.to_numpy()[:,None]+np.arange(1,51)])
    def features(phi):
        return np.stack([fun(n*phi) for n in range(1,5) for fun in (np.cos,np.sin)],axis=-1)
    return dict(predicted=features(phi_pred),oracle=features(np.concatenate(measured).astype(float)))


def conditions(bundle):
    y=bundle['y'].numpy()
    p=y[:,26:,5]
    delta=np.diff(y[:,25:,5],axis=1)
    roll=abs(y[:,25:26,0])
    roll_sp=bundle['u'][:,26:,0].numpy()
    activity=np.max(abs(roll_sp-roll_sp[:,:1]),axis=1,keepdims=True)
    return abs(p),abs(delta),roll,activity


def strata(bundle,cut):
    p,dp,roll,act=conditions(bundle)
    spike=dp>=cut[1]
    high=p>=cut[0]
    return {'all':np.ones_like(high),'spike':spike,'large_nonspike':high&~spike,
            'ordinary':~high&~spike,'low_abs_roll':roll<cut[2],'high_abs_roll':roll>=cut[2],
            'low_roll_activity':act<cut[3],'high_roll_activity':act>=cut[3]}


def describe_residual(model,seed,val,target,pred,err,angular,masks):
    freq,regimes=[],[]
    spec=dct(err,axis=1,norm='ortho')**2/50
    for flight,ix in groups(val):
        power={name:spec[ix,sl].sum(1).mean() for name,sl in SPECTRAL_BANDS.items()}
        total=(err[ix]**2).mean()
        np.testing.assert_allclose(sum(power.values()),total)
        freq.append(dict(model=model,seed=seed,flight=flight,total=total,
                         angular_mse_sum=angular[ix].sum(-1).mean(),**power))
        for name,mask in masks.items():
            selected=np.broadcast_to(mask,target.shape)[ix]
            e=err[ix][selected]
            y=target[ix][selected]
            yp=pred[ix,:,5][selected]
            regimes.append(dict(model=model,seed=seed,flight=flight,regime=name,n=e.size,
                                rmse=np.mean(e**2)**.5,mae=np.abs(e).mean(),bias_pred_minus_true=-e.mean(),
                                true_rms=np.mean(y**2)**.5,pred_rms=np.mean(yp**2)**.5,
                                point_share=selected.mean(),error_energy_share=(e**2).sum()/(err[ix]**2).sum()))
    return freq,regimes


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    (train,val),stats=prior.load_split('cpu')
    clock=prior.PhaseClock(stats)
    ft,fv=phase_bank(train,clock),phase_bank(val,clock)
    cuts=[np.quantile(a,q) for a,q in zip(conditions(train),(.90,.95,.5,.5))]
    masks=strata(val,cuts)
    target=val['y'][:,26:,5].double().numpy()
    cases={'1':[0,1],'2':[2,3],'3':[4,5],'4':[6,7],'12':[0,1,2,3],'34':[4,5,6,7],'1234':list(range(8))}
    freq,regimes,oracle,heads,train_associations=[],[],[],[],[]
    for model in ('M0','M5','M6'):
        for seed in CFG['seeds']:
            net,_=prior.restore(model,seed,3200,stats)
            pred=run_windows(net,val).double().numpy()
            err=target-pred[:,:,5]
            angular=(val['y'][:,26:,5:8].double().numpy()-pred[:,:,5:8])**2
            terr=(train['y'][:,26:,5]-run_windows(net,train)[:,:,5]).double().numpy()
            spectrum,cohorts=describe_residual(model,seed,val,target,pred,err,angular,masks)
            freq.extend(spectrum)
            regimes.extend(cohorts)
            for source,tx in ft.items():
                vx=fv[source]
                for flight,ix in groups(train):
                    e=terr[ix].ravel()
                    for n in range(1,5):
                        feature=tx[ix,:,2*n-2:2*n].reshape(-1,2)
                        train_associations.append(dict(model=model,seed=seed,flight=flight,source=source,
                              harmonic=n,corr_cos=np.corrcoef(e,feature[:,0])[0,1],
                              corr_sin=np.corrcoef(e,feature[:,1])[0,1]))
                for key,cols in cases.items():
                    x=tx[:,:,cols].reshape(-1,len(cols))
                    coef=np.linalg.lstsq(x,terr.ravel(),rcond=None)[0]
                    heads.append(dict(model=model,seed=seed,source=source,harmonics=key,coefficients=json.dumps(coef.tolist())))
                    yhat=vx[:,:,cols]@coef
                    for flight,ix in groups(val):
                        e=err[ix].ravel()
                        post=e-yhat[ix].ravel()
                        row=dict(model=model,seed=seed,flight=flight,source=source,harmonics=key,
                                 base_mse=np.mean(e**2),post_mse=np.mean(post**2),post_rmse=np.mean(post**2)**.5)
                        if len(key)==1:
                            for j,label in enumerate(('cos','sin')):
                                row['corr_'+label]=np.corrcoef(e,vx[ix,:,cols[j]].ravel())[0,1]
                        oracle.append(row)
    RESULT.mkdir(exist_ok=True,parents=True)
    for name,rows in [('p_bands',freq),('p_regimes',regimes),('p_harmonics',oracle),('p_train_heads',heads),('p_train_associations',train_associations)]:
        pd.DataFrame(rows).to_csv(RESULT/f'{name}.csv',index=False)
    (RESULT/'p_thresholds.json').write_text(json.dumps(dict(zip(
        ['abs_p_rad_s','abs_grid_delta_p_rad_s','abs_origin_roll_rad','roll_sp_deviation_rad'],cuts)),indent=2)+'\n')


@torch.inference_mode()
def candidates():
    torch.set_num_threads(1)
    (_,val),_=prior.load_split('cpu')
    levels=json.loads((RESULT/'p_thresholds.json').read_text())
    masks=strata(val,[levels[k] for k in ('abs_p_rad_s','abs_grid_delta_p_rad_s','abs_origin_roll_rad','roll_sp_deviation_rad')])
    target=val['y'][:,26:,5].double().numpy()
    freq,regimes=[],[]
    for model in ('AngLinear','AngTanh','GRU','GRUphase'):
        for seed in CFG['seeds']:
            net,_=load_predictor(model,seed,3200)
            pred=run_windows(net,val).double().numpy()
            err=target-pred[:,:,5]
            angular=(val['y'][:,26:,5:8].double().numpy()-pred[:,:,5:8])**2
            b,g=describe_residual(model,seed,val,target,pred,err,angular,masks)
            freq.extend(b)
            regimes.extend(g)
    pd.DataFrame(freq).to_csv(RESULT/'p_candidate_bands.csv',index=False)
    pd.DataFrame(regimes).to_csv(RESULT/'p_candidate_regimes.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--candidates',action='store_true')
    if parser.parse_args().candidates:
        candidates()
    else:
        main()
