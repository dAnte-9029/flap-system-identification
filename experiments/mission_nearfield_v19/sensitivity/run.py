"""Paired, finite interventions on frozen states and TCN input tokens."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
V18 = HERE.parents[1]/'mission_dynamics_v18'
sys.path.insert(0,str(V18))
from verify import build_cpu, v16

# Zero-based steps corresponding to 20, 220 and 520 ms.
PULSES = (0,10,25)
ARMS = ('rate_direct','rate_propagation')
N_DIRECTIONS = 64


def inputs(split):
    return [v16.array(f'{split}_{key}') for key in ('y','head','u','phase')]


def args(arrays, rows):
    y, head, u, phase = arrays
    return [torch.from_numpy(np.array(x[rows],copy=True)) for x in (y[:,:26],head,u,phase)]+[None]


def scales(m, body, arrays, frame):
    states, deltas = [], {i:[] for i in PULSES}
    for start in range(0,len(frame),256):
        inp = args(arrays,np.arange(start,min(len(frame),start+256)))
        hist, tape = m.encode_inputs(*inp)
        base = body.temporal
        context = torch.cat([hist[:,-1,:8],base.enc(hist)[1][0]],dim=-1)
        token = base.project(torch.cat([context[:,None].expand(-1,50,-1),tape[:,:,:3]],dim=-1))+base.phase(tape[:,:,3:])
        states.append(body.initial(hist.flatten(1)).tanh().numpy())
        for i in PULSES:
            # Same context, adjacent real training references and clock features;
            # use forward neighbour only to calibrate the train distribution.
            deltas[i].append((token[:,i+1]-token[:,i]).numpy())
    states = np.concatenate(states)
    pairs=[]
    for _,group in frame.groupby(['flight','segment','key']):
        g=group.sort_values('idx')
        contiguous=(np.diff(g.idx)==10) & (np.diff(g.t_us)==200000)
        pairs.append(np.stack([g.index[:-1][contiguous],g.index[1:][contiguous]],axis=1))
    pairs=np.concatenate(pairs)
    deltas={f'token_{(i+1)*20}':np.concatenate(v) for i,v in deltas.items()}
    deltas['initial']=states[pairs[:,1]]-states[pairs[:,0]]
    result,details={},{}
    for name,value in sorted(deltas.items()):
        norm=np.linalg.norm(value,axis=1)
        quantiles=np.quantile(norm,[.25,.5,.75,.95])
        # All arms use the same selection of real train changes and window-to-donor mapping.
        admissible=np.flatnonzero(norm>1e-7)
        select=np.random.default_rng(170019).choice(admissible,N_DIRECTIONS,replace=False)
        result[name]=torch.tensor(quantiles[1]*value[select]/norm[select,None],dtype=torch.float32)
        details[name]=dict(n=len(value),q25=quantiles[0],median=quantiles[1],q75=quantiles[2],
                           q95=quantiles[3],nonzero=len(admissible),donor_indices=select.tolist())
    return result,details


def intervene(model,body,inps,name,delta,sign):
    applied=[]
    if name=='initial':
        def hook(_, pair):
            forcing, initial = pair
            b=len(delta)
            old=initial.reshape(1,b,-1,32)
            # Stay inside the tanh state range, retaining the actual applied norm.
            new=(old + sign*delta[None,:,None,:]).clamp(-1,1)
            applied.append((new[0,:,0]-old[0,:,0]).norm(dim=-1).numpy())
            return forcing, new.reshape_as(initial)
        target=body.transition
    else:
        step=int(name.split('_')[1])//20-1
        def hook(_, pair):
            x=pair[0].clone()
            x[:,:,step]+=sign*delta
            applied.append(delta.norm(dim=-1).numpy())
            return (x,)
        target=body.temporal.layers
    handle=target.register_forward_pre_hook(hook)
    try:
        output=model(*inps).numpy()
    finally:
        handle.remove()
    return output,applied[0]


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    train=v16.roster('train')
    dev=v16.roster('dev').query("scope=='new_mission'")
    assert (len(train),len(dev),dev.flight.nunique())==(32086,15727,34)
    assert not set(train.date)&set(dev.date)
    tr_in=inputs('train'); de_in=inputs('dev')
    rec, scale_rows, checks, direction_arrays=[],[],[],{}
    for seed in v16.SEEDS:
        for arm in ARMS:
            model=build_cpu(arm,seed)
            model.net.load_state_dict(torch.load(V18/'weights'/f'{arm}_{seed}.pt',map_location='cpu',weights_only=False)['network'])
            body=model.net.baseline.backbone.base
            bank,meta=scales(model,body,tr_in,train)
            for key,value in bank.items():
                direction_arrays[f'{arm}_{seed}_{key}']=value.numpy()
            saved=np.load(V18/'predictions'/f'{arm}_{seed}.npy',mmap_mode='r')
            parity,causal=0.,0.
            magnitudes={key:[] for key in bank}
            for (date,flight),group in dev.groupby(['date','flight']):
                rows=group.index.to_numpy()
                acc={key:np.zeros((50,8)) for key in bank}
                for start in range(0,len(rows),128):
                    ids=rows[start:start+128]
                    inps=args(de_in,ids)
                    ref=model(*inps).numpy()
                    parity=max(parity,float(np.abs(ref-saved[ids]).max()))
                    for name,directions in bank.items():
                        delta=directions[ids%N_DIRECTIONS]
                        for sign in (-1,1):
                            out,mag=intervene(model,body,inps,name,delta,sign)
                            magnitudes[name].append(mag)
                            change=out-ref
                            if name.startswith('token_') and name!='token_20':
                                upto=int(name.split('_')[1])//20-1
                                causal=max(causal,float(np.abs(change[:,:upto]).max()))
                            acc[name]+=.5*np.square(change,dtype=np.float64).sum(0)
                for name,value in acc.items():
                    response=np.sqrt(value/len(rows))
                    energy=(response/model.ys.numpy())**2
                    for j,a in enumerate(response):
                        rec.append((seed,arm,date,flight,len(rows),name,(j+1)*20,*a,np.linalg.norm(a[2:5]),
                                    np.linalg.norm(a[5:]),energy[j].mean()**.5))
            assert parity<1e-4 and causal<1e-6,(parity,causal)
            for name,values in meta.items():
                actual=np.concatenate(magnitudes[name])
                scale_rows.append(dict(seed=seed,arm=arm,feature=name,applied_l2_mean=float(actual.mean()),
                                       applied_l2_min=float(actual.min()),**values))
            checks.append(dict(seed=seed,arm=arm,archive_max_abs=parity,pre_impulse_max_abs=causal))
            print(arm,seed,parity,causal,flush=True)
    df=pd.DataFrame(rec,columns=['seed','arm','date','flight','n','feature','lead_ms',*v16.AXES,'v_vec','w_vec','norm8'])
    df.to_parquet(HERE/'flight.parquet',index=False)
    metrics=[*v16.AXES,'v_vec','w_vec','norm8']
    dates=df.groupby(['seed','arm','date','feature','lead_ms'])[metrics].mean()
    dates.to_parquet(HERE/'date.parquet')
    dates.groupby(['arm','feature','lead_ms']).mean().to_csv(HERE/'summary.csv')
    (HERE/'calibration.json').write_text(json.dumps(scale_rows,indent=2)+'\n')
    (HERE/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    np.savez_compressed(HERE/'train_directions.npz',**direction_arrays)


if __name__=='__main__':
    main()
