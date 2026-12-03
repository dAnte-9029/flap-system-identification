"""Regenerate physical forecasts from a checkpoint, or verify every archived window."""
import argparse
import numpy as np
import pandas as pd
import torch
from analyze_v21 import OUT,args,arrays,load,get_pred,support,tag
from inventory import jobs

@torch.inference_mode()
def replay(arm,seed,fold,write=False):
    split,frame=support(fold)
    keys=frame.index.to_numpy()
    net=load(arm,seed,fold)
    inputs=arrays(split)
    pred=np.concatenate([net(*args(inputs,k)).numpy() for k in np.array_split(keys,1+len(keys)//256)])
    dest=OUT/'predictions'/(tag(arm,seed,fold)+'.npy')
    if write and not dest.exists():
        dest.parent.mkdir(exist_ok=True)
        with dest.with_suffix('.tmp').open('wb') as f: np.save(f,pred)
        dest.with_suffix('.tmp').replace(dest)
        return None
    archive=get_pred(arm,seed,fold,frame)
    np.testing.assert_allclose(pred,archive,atol=6e-5,rtol=2e-5)
    return float(abs(pred-archive).max())

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--arm',action='append')
    ap.add_argument('--seed',type=int,default=17)
    ap.add_argument('--fold',type=int)
    ap.add_argument('--write-missing',action='store_true')
    ap.add_argument('--record',action='store_true')
    a=ap.parse_args()
    torch.set_num_threads(1)
    rows=[]
    for arm,seed,fold,_,_ in jobs():
        if seed!=a.seed or fold!=a.fold or (a.arm and arm not in a.arm): continue
        diff=replay(arm,seed,fold,a.write_missing)
        rows.append((arm,seed,fold,len(support(fold)[1]),diff))
        print(arm,seed,fold,diff,flush=True)
    if a.record:
        pd.DataFrame(rows,columns='arm seed fold windows max_abs_difference'.split()).to_csv(OUT/'tables'/('full_replay_'+str(a.seed)+'_'+str(a.fold)+'.csv'),index=False)
