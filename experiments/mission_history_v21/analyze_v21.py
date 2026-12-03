"""Replay archive rows, validate support and causal prefixes, score V20 metrics."""
import argparse
import time
import numpy as np
import pandas as pd
import torch
from mechanism_v21 import OUT,V20,Mechanism,v16
from inventory import jobs
from evaluation import BANDS,METRICS,evaluate,predictions,arrays,args,checkpoint,wrapper
from final_model import build_arm

ALIAS={'GRU-AB':'AB','GRU-C':'C','GRU-AC':'AC','GRU-BC':'BC','GRU-ABC':'Full'}
AXES=METRICS[:8]
def tag(arm,seed,fold):
    return f'{arm}_{seed}'+('' if fold is None else f'_fold{fold}')

def load(arm,seed,fold):
    path=OUT/'weights'/(tag(arm,seed,fold)+'.pt')
    if path.exists():
        net=Mechanism(arm,seed)
    else:
        old=ALIAS[arm]
        if old=='Full' and (fold is None or seed==17):
            path=V20.parent/'mission_nearfield_v19'/'weights'/(tag('joint_direct',seed,fold)+'.pt')
        elif old=='C':
            path=V20.parent/'mission_phase_tcn'/'weights'/f'P2_{seed}_8000.pt'
        elif old=='AC':
            path=V20.parent/'mission_output_v15'/'weights'/f'HistorySkipPhase_{seed}_8000.pt'
        else:
            path=V20/'weights'/(tag(old,seed,fold)+'.pt')
        net=v16.fit.network('P2') if old=='C' else v16.build(v16.AB_PHASE).baseline if old=='AC' else build_arm(old,seed)
    ck=checkpoint(path)
    assert ck['step']==8000
    net.load_state_dict(ck['network'])
    return wrapper(net,ck['stats'],ck['clock']).eval()

def support(fold):
    split='dev' if fold is None else 'train'
    frame=v16.roster(split)
    return split,frame.query("scope=='new_mission'") if fold is None else frame[frame.fold==fold]

def get_pred(arm,seed,fold,frame):
    file=OUT/'predictions'/(tag(arm,seed,fold)+'.npy')
    if file.exists(): return np.load(file,mmap_mode='r')
    return predictions('dev' if fold is None else 'train',ALIAS[arm],seed,fold,frame)

@torch.inference_mode()
def score(arm,seed,fold):
    key=tag(arm,seed,fold)
    dest=OUT/'scores'/(key+'.parquet')
    if dest.exists(): return
    split,frame=support(fold)
    p=get_pred(arm,seed,fold,frame)
    assert p.shape==(len(frame),50,8) and np.isfinite(p).all()
    model=load(arm,seed,fold)
    ins=arrays(split)
    ids=np.linspace(0,len(frame)-1,64,dtype=int)
    batch=args(ins,frame.index.to_numpy()[ids])
    replay=model(*batch)
    diff=float(abs(replay.numpy()-p[ids]).max())
    np.testing.assert_allclose(replay.numpy(),p[ids],atol=6e-5,rtol=2e-5)
    prefix=0.
    for k in (1,5,10,14,25,49):
        modified=batch.copy()
        modified[2]=batch[2].clone()
        modified[2][:,26+k:]+=model.us*2
        prefix=max(prefix,float(abs(model(*modified)[:,:k]-replay[:,:k]).max()))
    assert prefix<2e-6
    rows=[]
    verification=dict(arm=arm,seed=seed,fold=fold,windows=len(frame),replay_max=diff,prefix_max=prefix)
    if arm in ALIAS and not (OUT/'weights'/(key+'.pt')).exists():
        prev=pd.read_parquet(V20/'scores'/f'{split}_{ALIAS[arm]}.parquet')
        matching=prev[prev.seed==seed]
        if fold is not None: matching=matching[matching.fold==fold]
        df=matching.assign(arm=arm)
        assert set(df.flight)==set(frame.flight)
    else:
        pos,psi=[v16.array(split+'_'+x) for x in ('pos','psi')]
        for (date,flight),ii in frame.groupby(['date','flight']).indices.items():
            source=frame.index.to_numpy()[ii]
            true=ins[0][source,25:]
            vals=evaluate(p[ii],true,pos[source],psi[source],BANDS)
            integ=(.02*(p[ii,:,2:5]-true[:,1:,2:5])).cumsum(1)
            for band,(lo,hi) in BANDS.items():
                rows.append((split,seed,fold,date,flight,arm,band,len(ii),*vals[band],np.sqrt(np.square(integ[:,lo:hi]).sum(-1).mean())))
        df=pd.DataFrame(rows,columns=['split','seed','fold','date','flight','arm','band','windows',*METRICS,'integrated_velocity_error'])
    pd.DataFrame([verification]).to_csv(OUT/'checks'/(key+'.csv'),index=False)
    df.to_parquet(dest,index=False)

if __name__=='__main__':
    torch.set_num_threads(1)
    for d in ('scores','checks'): (OUT/d).mkdir(exist_ok=True)
    for arm,seed,fold,_,action in jobs():
        if action!='train' or (OUT/'predictions'/(tag(arm,seed,fold)+'.npy')).exists():
            score(arm,seed,fold)
