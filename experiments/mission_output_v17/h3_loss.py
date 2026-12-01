"""Audit V2's actual D2 objective, waveform geometry, and shared gradients."""
from pathlib import Path
import sys
import itertools
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'mission_angular_v16'))
import v16
OUT = HERE / 'results'
SEGMENTS = ((0,10), (10,25), (25,50), (0,50))
STEPS = (3200,4800,5600,6400,7200,8000)


def decomposition(pred, obs):
    """Population variances, each row a waveform at fixed lead support."""
    pred, obs = pred.astype('f8'), obs.astype('f8')
    mp, mt = pred.mean(1), obs.mean(1)
    x, y = pred-mp[:,None], obs-mt[:,None]
    sx, sy = x.std(1), y.std(1)
    cov = np.mean(x*y, axis=1)
    mse = np.mean((pred-obs)**2, axis=1)
    mean_error = (mp-mt)**2
    amp_error = (sx-sy)**2
    timing_error = 2*(sx*sy-cov)
    np.testing.assert_allclose(mse, mean_error+amp_error+timing_error, atol=1e-9)
    return dict(mse=mse, mean_sq=mean_error, amp_sq=amp_error, decorrelation=timing_error,
                mean_diff=mt-mp, sd_diff=sy-sx, pred_sd=sx, true_sd=sy,
                rho=cov/np.maximum(1e-12,sx*sy), low=(cov>=.5*sx*sy)&(sx<.8*sy))


def audit_split(split):
    batch, frame = v16.data(split)
    rows = np.arange(len(frame)) if split=='train' else np.flatnonzero(frame.scope=='new_mission')
    batch = {k: v[rows] for k,v in batch.items()}
    frame = frame.iloc[rows].reset_index(drop=True)
    obs = batch['y'][:,26:]
    loss_table, shapes = [], []
    for seed in v16.SEEDS:
        model = v16.original(v16.AB_PHASE,seed)
        stats = v16.ck(v16.AB_PHASE,seed)['stats']
        for step in STEPS:
            cp = v16.V15/'weights'/f'{v16.AB_PHASE}_{seed}_{step}.pt'
            weights = torch.load(cp,weights_only=False,map_location='cpu')
            model.net.load_state_dict(weights['network'])
            with torch.inference_mode():
                pred = np.concatenate([
                    model(*v16.fit.input_args({k:v[i:i+256] for k,v in batch.items()})).cpu().numpy()
                    for i in range(0,len(frame),256)])
            if step==8000 and split=='dev':
                np.testing.assert_allclose(pred,v16.archived(v16.AB_PHASE,seed)[rows],atol=2e-5)
            if step==8000:
                norm_scale=np.asarray(stats['ys'])**2
                for (date,flight), ids in frame.groupby(['date','flight']).indices.items():
                    mse=((pred[ids]-obs[ids])**2).mean(0,dtype='f8')
                    for lead, axis in itertools.product(range(50), range(8)):
                        scaled=mse[lead,axis]/norm_scale[axis]
                        loss_table.append((split,seed,date,flight,len(ids),lead+1,v16.AXES[axis],
                                           mse[lead,axis],scaled,scaled*stats['weights'][axis]/400))
            for start,end in SEGMENTS:
                geom = decomposition(pred[:,start:end,5],obs[:,start:end,5])
                values=pd.DataFrame(geom)
                values['aligned_low'] = geom['low']
                values[['flight','date']] = frame[['flight','date']]
                avg=values.groupby(['flight','date','aligned_low']).sum().reset_index()
                avg['windows']=values.groupby(['flight','date','aligned_low']).size().to_numpy()
                shapes.append(avg.assign(split=split,seed=seed,step=step,start=start+1,end=end))
    pd.concat(shapes).to_parquet(OUT/f'h3_wave_{split}.parquet',index=False)
    cols='split seed date flight n lead axis physical_mse normalized_mse weighted_contribution'.split()
    pd.DataFrame(loss_table,columns=cols).to_parquet(OUT/f'h3_loss_{split}.parquet',index=False)


def gradient_audit():
    batch, r = v16.data('train')
    records, dots = [], []
    # Compare different checkpoints and seeds on identical date-balanced batches.
    rng=np.random.default_rng(117)
    batches=[np.concatenate([rng.choice(ids,8,replace=False) for ids in r.groupby('date').indices.values()])
             for _ in range(6)]
    np.save(OUT/'h3_gradient_rows.npy',np.stack(batches))
    for seed in v16.SEEDS:
        model=v16.original(v16.AB_PHASE,seed)
        weight=torch.tensor(v16.ck(v16.AB_PHASE,seed)['stats']['weights'],device='cuda')
        trunk=model.net.baseline.base
        params=list(trunk.enc.parameters())+list(trunk.layers.parameters())
        for step in (3200,6400,8000):
            cp=v16.V15/'weights'/f'{v16.AB_PHASE}_{seed}_{step}.pt'
            model.net.load_state_dict(torch.load(cp,weights_only=False,map_location='cpu')['network'])
            model.train()  # cuDNN GRU backward
            for i,ids in enumerate(batches):
                chunk={k:v[ids] for k,v in batch.items()}
                h,tape=model.encode_inputs(*v16.fit.input_args(chunk))
                out=model.net(h,tape)
                target=(torch.as_tensor(chunk['y'][:,26:],device='cuda')-model.ym)/model.ys
                error=(out-target).square()*weight
                gradients={}
                def calc(name, scalar, count):
                    vals=torch.autograd.grad(scalar,params,retain_graph=True)
                    grad=torch.cat([v.detach().flatten() for v in vals])
                    gradients[name]=grad
                    records.append((seed,step,i,name,count,scalar.item(),grad.norm().item()))
                for j,axis in enumerate(v16.AXES):
                    calc(axis,error[:,:,j].sum()/error.numel(),len(ids))
                for start,end in SEGMENTS[:-1]:
                    term=error[:,start:end]
                    calc(f'angular_{start+1}_{end}',term[:,:,5:].sum()/error.numel(),len(ids))
                    calc(f'p_{start+1}_{end}',term[:,:,5].sum()/error.numel(),len(ids))
                    xx=out[:,start:end,5].detach().cpu().numpy()
                    yy=target[:,start:end,5].cpu().numpy()
                    low=decomposition(xx,yy)['low']
                    for name,mask in [('low',low),('rest',~low)]:
                        calc(f'p_{start+1}_{end}_{name}',term[mask,:,5].sum()/error.numel(),int(mask.sum()))
                gradients['other_outputs']=sum(gradients[a] for a in v16.AXES if a!='p')
                gradients['angular_11_50']=gradients['angular_11_25']+gradients['angular_26_50']
                for (a,x),(b,y) in itertools.combinations(gradients.items(),2):
                    rawdot=torch.dot(x,y).item()
                    cosine=rawdot/max(1e-14,x.norm().item()*y.norm().item())
                    dots.append((seed,step,i,a,b,rawdot,cosine))
    pd.DataFrame(records,columns='seed step batch term n loss grad_norm'.split()).to_csv(OUT/'h3_gradients.csv.gz',index=False)
    pd.DataFrame(dots,columns='seed step batch first second dot cosine'.split()).to_parquet(OUT/'h3_gradient_pairs.parquet',index=False)


def probe():
    """Fixed-base inner leave-date-out. Targets only enter the fitting subset."""
    from scipy.linalg import solve
    batch,r=v16.data('train')
    output=[]
    for fold in range(3):
        z=np.load(v16.HERE/'predictions'/f'{v16.AB_PHASE}_fold{fold}.npz')
        rows=z['rows']; r0=r.iloc[rows].reset_index(drop=True)
        h=batch['y'][rows,:26]; controls=batch['u'][rows,:26]
        # Use only origin-available observations for all conditional estimates.
        parts=[h[:,-1],h.mean(1),h.std(1),h[:,-1]-h[:,-6],controls[:,-1],controls.std(1)]
        X=np.column_stack(parts)
        for start,end in SEGMENTS:
            raw=z['pred'][:,start:end,5];truth=batch['y'][rows,26+start:26+end,5]
            geom=decomposition(raw,truth)
            labels=['mean_sq','amp_sq','decorrelation','mean_diff','sd_diff']
            T=np.column_stack([geom[k] for k in labels])
            for date in r0.date.unique():
                train=r0.date.to_numpy()!=date
                test=~train
                x=(X-X[train].mean(0))/X[train].std(0).clip(1e-4)
                offset=T[train].mean(0)
                coeff=solve(x[train].T@x[train]+.05*train.sum()*np.eye(x.shape[1]),
                            x[train].T@(T[train]-offset),assume_a='pos')
                pred=x[test]@coeff+offset
                for flight,j in r0[test].groupby('flight').indices.items():
                    err=np.square(pred[j]-T[test][j]).sum(0)
                    base=np.square(T[test][j]-offset).sum(0)
                    output.extend((fold,date,flight,start+1,end,name,len(j),raw_sse,sse) for name,raw_sse,sse in zip(labels,base,err))
    pd.DataFrame(output,columns='fold date flight first last target n constant_sse probe_sse'.split()).to_csv(OUT/'h3_component_probe.csv.gz',index=False)


if __name__=='__main__':
    v16.fit.gpu()
    gradient_audit()
    audit_split('train')
    audit_split('dev')
    probe()
