"""Common physical scores within flight, and deterministic paired window selection."""
from final_model import OUT,build_arm,v16
from verify_models import wrapper,args,arrays,checkpoint
from transition import evaluate,METRICS,RANGES,V19
import numpy as np
import pandas as pd
import torch
ARCH=OUT.parent/'mission_output/archive'
V15=OUT.parent/'mission_output_v15'
BANDS=dict(RANGES,**{str(20*(i+1)):(i,i+1) for i in range(50)})
SEEDS=(17,23,42)

@torch.inference_mode()
def predictions(split,arm,seed,fold,frame):
    ids=frame.index.to_numpy()
    suffix=str(seed)+('' if fold is None else f'_fold{fold}')
    new=OUT/'predictions'/f'{arm}_{suffix}.npy'
    if new.exists():
        return np.load(new,mmap_mode='r')
    if arm in ('Full','dense','prop'):
        tag={'Full':'direct','dense':'dense8','prop':'prop'}[arm]
        ck=checkpoint(V19/'weights'/f'joint_{tag}_{suffix}.pt')
        net=build_arm(arm,seed)
        net.load_state_dict(ck['network'])
        model=wrapper(net,ck['stats'],ck['clock']).eval()
        inputs=arrays(split)
        return np.concatenate([model(*args(inputs,ids[i:i+256])).numpy() for i in range(0,len(ids),256)])
    if fold is not None:
        if seed!=17 or arm not in ('P0','V2'):
            raise FileNotFoundError(new)
        if arm=='P0':
            return v16.array('oof_P0')[ids]
        with np.load(v16.PRED/f'{v16.AB_PHASE}_fold{fold}.npz') as z:
            np.testing.assert_array_equal(ids,z['rows'])
            return z['pred']
    if arm in ('AC','V2'):
        tag='HistorySkipPhase' if arm=='AC' else v16.AB_PHASE
        return np.load(V15/'predictions'/f'{tag}_{seed}.npy',mmap_mode='r')[ids]
    if arm in ('hold','linear'):
        y=v16.array('dev_y')[ids,:26]
        slope=(y[:,-1:]-y[:,-6:-5])/5 if arm=='linear' else 0
        return y[:,-1:]+np.arange(1,51,dtype='f4')[None,:,None]*slope
    return v16.array('dev_'+{'A':'HistorySkip','C':'P2','Base':'P0'}.get(arm,arm)+'_'+str(seed))[ids]

def score_job(split,seed,fold,arm):
    frame=v16.roster(split)
    frame=frame.query("scope=='new_mission'") if split=='dev' else frame[frame.fold==fold]
    pred=predictions(split,arm,seed,fold,frame)
    assert pred.shape==(len(frame),50,8) and np.isfinite(pred).all()
    obs=v16.array(split+'_y')[frame.index,25:]
    pos=v16.array(split+'_pos')[frame.index]
    psi=v16.array(split+'_psi')[frame.index]
    rows=[]
    for (date,flight),ii in frame.groupby(['date','flight']).indices.items():
        p=pred[ii]
        y=obs[ii]
        metrics=evaluate(p,y,pos[ii],psi[ii],BANDS)
        cum=(.02*(p[:,:,2:5]-y[:,1:,2:5])).cumsum(1)
        for band,vals in metrics.items():
            a,b=BANDS[band]
            rows.append((split,seed,fold,date,flight,arm,band,len(ii),*vals,np.sqrt((cum[:,a:b]**2).sum(-1).mean())))
    cols=['split','seed','fold','date','flight','arm','band','windows',*METRICS,'integrated_velocity_error']
    return pd.DataFrame(rows,columns=cols)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--folds',action='store_true')
    ap.add_argument('arms',nargs='+')
    a=ap.parse_args()
    torch.set_num_threads(1)
    dest=OUT/'scores'
    dest.mkdir(exist_ok=True)
    for arm in a.arms:
        split='train' if a.folds else 'dev'
        parts=[score_job(split,s,f,arm) for s in SEEDS for f in (range(3) if a.folds else [None])]
        pd.concat(parts).to_parquet(dest/f'{split}_{arm}.parquet',index=False)
        print(split,arm,flush=True)
