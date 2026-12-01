"""Decompose the 200→220 ms increment error into base and final head contribution."""
import numpy as np
import pandas as pd
import torch
from nearfield import HERE, base_features, v16
from verify_models import fresh, wrapper, args, arrays, checkpoint


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    roster=v16.roster('dev').query("scope=='new_mission'")
    inputs=arrays('dev')
    rows=[]
    for arm in ('V2','joint_direct','frozen_insample_direct'):
        for seed in v16.SEEDS:
            ck=v16.ck(v16.AB_PHASE,seed) if arm=='V2' else checkpoint(HERE/'weights'/f'{arm}_{seed}.pt')
            model=wrapper(v16.build(v16.AB_PHASE) if arm=='V2' else fresh(seed,False),ck['stats'],ck['clock'])
            model.net.load_state_dict(ck['network'])
            for (day,flight),group in roster.groupby(['date','flight']):
                totals=[]
                for ids in np.array_split(group.index,1+len(group)//256):
                    h,t=model.encode_inputs(*args(inputs,ids))
                    net=model.net
                    base,local=base_features(net.baseline if arm=='V2' else net.base,h,t)
                    if arm=='V2':
                        correction=torch.zeros_like(base[:,:10])
                        correction[:,:,5:]=net.correction(net.waveform(h),base)
                    else:
                        correction=net.head(h,local)
                    c=(correction[:,9]*model.ys).numpy().astype('f8')
                    motion=inputs[0][ids]
                    e=((base[:,10]-base[:,9])*model.ys).numpy().astype('f8')-(motion[:,36]-motion[:,35])
                    totals.append(np.stack([(e*e).sum(0),(c*c).sum(0),(-2*e*c).sum(0),((e-c)**2).sum(0)]))
                moment=sum(totals)/len(group)
                np.testing.assert_allclose(moment[:3].sum(0),moment[3],atol=1e-12)
                for i,axis in enumerate(v16.AXES):
                    rows.append((arm,seed,day,flight,axis,*moment[:,i]))
    f=pd.DataFrame(rows,columns=['arm','seed','date','flight','axis','base_mse','terminal_head_ms','cross','increment_mse'])
    f.to_parquet(HERE/'results'/'boundary_decomposition.parquet',index=False)
    f.groupby(['arm','seed','date','axis']).mean(numeric_only=True).groupby(['arm','axis']).mean().to_csv(HERE/'results'/'boundary_decomposition.csv')


if __name__=='__main__':
    main()
