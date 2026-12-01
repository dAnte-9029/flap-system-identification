"""Matched V2 training with the late-p amplitude term doubled, one fixed coefficient."""
import hashlib
import time
import numpy as np
import pandas as pd
import torch
from h3_loss import HERE, OUT, v16, decomposition, SEGMENTS


def train(seed):
    batch,roster=v16.data('train')
    torch.manual_seed(seed)
    model=v16.Predictor(v16.build(v16.AB_PHASE),'P2').cuda().train()
    original=v16.ck(v16.AB_PHASE,seed)
    w=torch.tensor(original['stats']['weights'],device='cuda')
    with torch.no_grad():
        h,tape=model.encode_inputs(*v16.fit.input_args(batch))
        target=(v16.fit.tensor(batch['y'][:,26:])-model.ym)/model.ys
    plans,_=v16.fit.sampling_plan(roster,seed,8000,False)
    raw_indices=np.concatenate([item[2].ravel() for item in plans.values()])
    digest=hashlib.sha256(raw_indices.astype('<i8').tobytes()).hexdigest()
    assert digest==original['sample_sha']
    lr=torch.tensor(v16.fit.schedule(1),device='cuda')
    optimizer=torch.optim.Adam(model.net.parameters(),lr=lr,capturable=True,fused=True)
    logs=[]
    start=time.monotonic()
    for bs,(indices,_,_,first) in plans.items():
        ix=torch.zeros(bs,device='cuda',dtype=torch.long)
        sums=torch.zeros(2,device='cuda')
        def update():
            optimizer.zero_grad(set_to_none=False)
            pred=model.net(h[ix],tape[ix])
            y=target[ix]
            l2=((pred-y).square().mean((0,1))*w).mean()
            amplitude=0.
            for lo,hi in SEGMENTS[1:3]:
                predicted=pred[:,lo:hi,5].std(1,correction=0)
                actual=y[:,lo:hi,5].std(1,correction=0)
                amplitude=amplitude+(predicted-actual).square().mean()*(hi-lo)/50
            amplitude=amplitude*w[5]/8
            (l2+amplitude).backward()
            torch.nn.utils.clip_grad_norm_(model.net.parameters(),1.)
            optimizer.step()
            sums.add_(torch.stack((l2.detach(),amplitude.detach())))
        for j,indices_for_step in enumerate(indices):
            k=first+j
            ix.copy_(indices_for_step)
            lr.fill_(v16.fit.schedule(k))
            if j==0:
                update()
            elif j==1:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    update()
                graph.replay()
            else:
                graph.replay()
            if k%400==0:
                value=sums.cpu().numpy()/400
                assert np.isfinite(value).all()
                assert int(next(iter(optimizer.state.values()))['step'])==k
                logs.append(dict(seed=seed,step=k,lr=lr.item(),l2=value[0],amplitude=value[1],elapsed=time.monotonic()-start))
                sums.zero_()
        del graph
    pd.DataFrame(logs).to_csv(HERE/'logs'/f'h3_amplitude_{seed}.csv',index=False)
    torch.save(dict(network=model.net.state_dict(),seed=seed,step=k,sample_sha=digest,stats=original['stats'],
                    clock=original['clock'],model='V2_late_amplitude',amplitude_coefficient=1.),
               HERE/'weights'/f'h3_amplitude_{seed}.pt')
    return model.eval()


def evaluate():
    packet,roster=v16.data('dev')
    ids=np.flatnonzero(roster.scope=='new_mission')
    frame=roster.iloc[ids].reset_index(drop=True)
    y=packet['y'][ids,26:]
    from support import rotate
    scores,shapes=[],[]
    for seed in v16.SEEDS:
        model=train(seed)
        dev={k:v[ids] for k,v in packet.items()}
        candidate,_=v16.forward(model,dev)
        np.save(HERE/'predictions'/f'h3_amplitude_{seed}.npy',candidate)
        for arm,pred in [('amplitude',candidate),('V2',v16.archived(v16.AB_PHASE,seed)[ids])]:
            mse=(pred-y)**2
            position=(.02*rotate(pred[:,:,2:5],-dev['psi'])).cumsum(1)-dev['pos']
            squared_position=np.square(position).sum(-1)
            for (date,flight),ii in frame.groupby(['date','flight']).indices.items():
                horizons=[('wave',0,50),('20-100',0,5),('120-200',5,10),('220-500',10,25),('520-1000',25,50)]
                horizons.extend((str(20*k),k-1,k) for k in range(1,51))
                for label,lo,hi in horizons:
                    axes=np.sqrt(mse[ii,lo:hi].mean((0,1),dtype='f8'))
                    scores.append((arm,seed,date,flight,len(ii),label,*axes,np.linalg.norm(axes[2:5]),
                                   np.linalg.norm(axes[5:]),np.sqrt(squared_position[ii,lo:hi].mean())))
                for lo,hi in SEGMENTS:
                    g=decomposition(pred[ii,lo:hi,5],y[ii,lo:hi,5])
                    shapes.append(dict(arm=arm,seed=seed,date=date,flight=flight,n=len(ii),first=lo+1,last=hi,
                                       **{k:v.mean() for k,v in g.items()}))
        print(seed, '8000 steps, seed-matched sample hash, scores complete',flush=True)
    columns=['arm','seed','date','flight','n','horizon',*v16.AXES,'v_vec','w_vec','position']
    df=pd.DataFrame(scores,columns=columns)
    df.to_parquet(OUT/'h3_candidate_flight.parquet',index=False)
    numeric=[*v16.AXES,'v_vec','w_vec','position']
    days=df.groupby(['arm','seed','date','horizon'])[numeric].mean().reset_index()
    days.to_parquet(OUT/'h3_candidate_days.parquet',index=False)
    days.groupby(['arm','horizon'])[numeric].mean().to_csv(OUT/'h3_candidate_summary.csv')
    pd.DataFrame(shapes).to_csv(OUT/'h3_candidate_shape.csv.gz',index=False)


if __name__=='__main__':
    v16.fit.gpu()
    evaluate()
