"""Refit training-only D2 statistics and frequency response to verify the archived folds."""
import json
import numpy as np
import pandas as pd
import torch
from mechanism_v21 import OUT,v16
from data import fit_stats

def main():
    batch,r=v16.data('train')
    batch['phase']=v16.grid_phase(r)
    audit=[]
    for fold in (None,0,1,2):
        mask=np.ones(len(r),bool) if fold is None else (r.fold!=fold).to_numpy()
        sub={k:v[mask] for k,v in batch.items() if k in ('u','y','phase')}
        # Extra observations are unused by this contract.
        sub['extra']=np.zeros((mask.sum(),1,2),dtype='f4')
        stats=fit_stats(sub)
        clock,_=v16.fit_clock(sub,r[mask])
        if fold is None:
            ck=v16.ck(v16.AB_PHASE,17)
            refclock=ck['clock']
        else:
            ck=torch.load(v16.HERE/'weights'/f'{v16.AB_PHASE}_fold{fold}.pt',map_location='cpu',weights_only=False)
            refclock=json.loads((v16.OUT/f'clock{fold}.json').read_text())
            np.savez_compressed(OUT/'tables'/f'held_phase_fold{fold}.npz',rows=r.index[~mask],phase=batch['phase'][~mask,26:,0])
        for typ,actual,ref,keys in [('D2',stats,ck['stats'],('ym','ys','um','us','weights')),('clock',clock,refclock,('delay','p','bias','gain','train_mse'))]:
            for key in keys:
                delta=float(np.max(np.abs(np.array(actual[key])-np.array(ref[key]))))
                audit.append((fold,mask.sum(),r[mask].date.nunique(),typ,key,delta))
                np.testing.assert_allclose(actual[key],ref[key],atol=2e-6,rtol=1e-6)
    pd.DataFrame(audit,columns='fold windows dates component field max_abs'.split()).to_csv(OUT/'tables/fold_refit.csv',index=False)
if __name__=='__main__':main()
