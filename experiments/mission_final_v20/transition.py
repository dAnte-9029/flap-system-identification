"""Replay six frozen checkpoints and compare one predeclared terminal taper."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd
import torch
OUT = Path(__file__).resolve().parent
V19 = OUT.parent / "mission_nearfield_v19"
sys.path.insert(0, str(V19))
from verify_models import arrays, args, fresh, wrapper, checkpoint, support
from nearfield import base_features, v16
sys.path.insert(0, str(V19 / "e0"))
from run import evaluate, METRICS, RANGES

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    records, inventory = [], []
    bands = dict(RANGES)
    bands.update({str(20*(i+1)): (i,i+1) for i in range(50)})
    for seed,fold in [(17,i) for i in range(3)]+[(s,None) for s in v16.SEEDS]:
        split = "dev" if fold is None else "train"
        tag = f"joint_direct_{seed}" + ("" if fold is None else f"_fold{fold}")
        weight = V19/"weights"/(tag+".pt")
        ck = checkpoint(weight)
        assert (ck['seed'],ck['fold'],ck['step']) == (seed,fold,8000)
        model = wrapper(fresh(seed,False),ck['stats'],ck['clock'])
        model.net.load_state_dict(ck['network'])
        roster = v16.roster(split)
        ids = support(fold,roster)
        inputs = arrays(split)
        pred = np.load(V19/"predictions"/(tag+".npy"),mmap_mode="r")
        terminal = []
        maxdiff = 0
        for start in range(0,len(ids),256):
            rows = ids[start:start+256]
            h,t = model.encode_inputs(*args(inputs,rows))
            base,local = base_features(model.net.base,h,t)
            c = model.net.head(h,local)
            base[:,:10] += c
            replay = (base*model.ys+model.ym).numpy()
            archive = pred[start:start+len(rows)]
            np.testing.assert_allclose(replay,archive,atol=5e-5,rtol=1e-5)
            maxdiff = max(maxdiff,float(abs(replay-archive).max()))
            terminal.append((c[:,-1]*model.ys).numpy())
        terminal = np.concatenate(terminal)
        inventory.append((tag,len(ids),hashlib.sha256(weight.read_bytes()).hexdigest(),maxdiff))
        pos,psi = [v16.array(split+'_'+key) for key in ('pos','psi')]
        for (date,flight),ix in roster.iloc[ids].groupby(['date','flight']).indices.items():
            rows = ids[ix]
            frozen = pred[ix]
            taper = frozen.copy()
            taper[:,10:14] += terminal[ix,None]*np.array([.896,.648,.352,.104])[None,:,None]
            for name,p in [('V19',frozen),('smoothstep',taper)]:
                result = evaluate(p,inputs[0][rows,25:],pos[rows],psi[rows],bands)
                records.extend((split,seed,date,flight,name,k,*v) for k,v in result.items())
    df = pd.DataFrame(records,columns=['split','seed','date','flight','arm','band',*METRICS])
    df.to_parquet(OUT/'transition_flights.parquet',index=False)
    keys=['split','arm','band']
    df.groupby(keys+['seed','date'])[METRICS].mean().groupby(keys+['seed']).mean().groupby(keys).mean().to_csv(OUT/'transition.csv')
    pd.DataFrame(inventory,columns=['checkpoint','windows','sha256','replay_max_abs']).to_csv(OUT/'frozen.csv',index=False)

if __name__ == '__main__':
    main()
