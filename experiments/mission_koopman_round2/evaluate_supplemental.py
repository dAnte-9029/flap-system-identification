import numpy as np
import pandas as pd
import torch
from common import OUT, ORIGINAL, INPUTS, event_features, groups, AXES, load_data, rollout, physical, full_scores
from supplemental import make
from frozen import phase_rows,bands
from evaluate import velocity_ned


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    (train,v),s=load_data('local','cpu')
    amps=np.quantile(abs(event_features(train)[1]),.75,axis=0)
    raw=train['u'][:,26:].numpy()
    lo,hi=raw.min((0,1)),raw.max((0,1))
    initial=v['u'][:,26].numpy()
    base=v['future'][:,:1].expand_as(v['future'])
    probes=[];modes=[]
    phase,_=phase_rows(v)
    metrics=[];spectra=[];training=[]
    for seed in (17,23,42):
        for kind in ('koopman','nonlinear','no_hidden','no_consistency'):
            for step in [1600,3200]:
                path=OUT/'weights'/f'{kind}_{seed}_{step}.pt'
                ck=torch.load(path,weights_only=True,map_location='cpu')
                assert (ck['kind'],ck['seed'],ck['steps'])==(kind,seed,step)
                assert all(torch.allclose(a,b,atol=2e-5,rtol=2e-5) for a,b in zip(s,ck['stats']))
                net=make(kind).eval()
                net.load_state_dict(ck['model'])
                pred=physical(rollout(net,v,v['future']),s)
                hp=0 if kind=='no_hidden' else 16
                for row in full_scores(pred,v,kind,'logged'):
                    metrics.append(dict(row,seed=seed,step=step,h=hp))
                for row in bands(velocity_ned(pred-v['y'][:,26:].numpy(),v),phase,v,kind):
                    spectra.append(dict(row,seed=seed,step=step,h=hp))
                if kind in ['koopman','nonlinear']:
                    basepred=physical(rollout(net,v,base),s)
                    for j,axis in enumerate([0,1,4]):
                        support=((initial>=lo)&(initial<=hi)).all(1)&(initial[:,j]-amps[j]>=lo[j])&(initial[:,j]+amps[j]<=hi[j])
                        cmds=base.clone()
                        cmds[:,:,j]+=amps[j]/s[3][j]
                        dy=physical(rollout(net,v,cmds),s)-basepred
                        for flight,ix in groups(v):
                            ix=ix[support[ix]]
                            for k in [9,24,49]:
                                probes.append(dict(model=kind,step=step,seed=seed,flight=flight,channel=INPUTS[j],
                                                   time=(k+1)*.02,response=dy[ix,k,axis].mean()))
                if kind=='koopman':
                    eig=np.linalg.eigvals(np.eye(24)+net.drift.weight.numpy())
                    for l in eig[eig.imag>=0]:
                        modes.append(dict(seed=seed,step=step,hz=abs(np.angle(l))/(2*np.pi*.02),radius=abs(l)))
                delta=np.nan
                if seed==17 and step==1600 and kind in ['koopman','nonlinear']:
                    old=torch.load(ORIGINAL/f'local_{kind}_16.pt',weights_only=True,map_location='cpu')
                    delta=max((a-old['model'][n]).abs().max().item() for n,a in ck['model'].items())
                training.append(dict(model=kind,seed=seed,step=step,parameters=sum(p.numel() for p in net.parameters()),
                                     initial400=ck['curve'][0][1],last400=ck['curve'][-1][1],
                                     seconds=ck['seconds'],original_max_weight_diff=delta))
    pd.DataFrame(probes).to_csv(OUT/'supplement_steps.csv',index=False)
    pd.DataFrame(modes).to_csv(OUT/'supplement_modes.csv',index=False)
    pd.DataFrame(metrics).to_csv(OUT/'supplement_per_flight.csv',index=False)
    pd.DataFrame(spectra).to_csv(OUT/'supplement_bands.csv',index=False)
    pd.DataFrame(training).to_csv(OUT/'training.csv',index=False)
    pd.DataFrame(metrics).groupby(['seed','model','step','horizon'])[AXES+['v_vec','w_vec','position_vec']].mean().to_csv(OUT/'supplement_summary.csv')


if __name__=='__main__':
    main()
