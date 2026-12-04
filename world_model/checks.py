"""Check the native predictor, action prefix, reissue contract and label integration."""
import numpy as np
import pandas as pd
import torch
from frozen import load,rollout
from mission_windows import collect,ARCH,OUT,SRC,AX,roster,rotate,HERE

def main():
    torch.set_num_threads(2)
    r,b=collect('dev',400,4)
    train=roster('train')
    assert set(train.date).isdisjoint(r.date) and set(train.flight).isdisjoint(r.flight)
    ids=r.archive_row.values
    valid_rows=roster('dev').index.get_indexer(ids)
    records=[]
    for arm in ['Full','P0','P2','wide']:
        for seed in ([17,23,42] if arm=='Full' else [17]):
            m=load(arm,seed).cuda()
            p,y,u=rollout(m,b,50,50,dev='cuda')
            if arm in ['P0','P2']:
                official=np.load(ARCH/f'dev_{arm}_{seed}.npy',mmap_mode='r')[ids]
            else:
                official=np.load(SRC/'mission_final_v20/predictions'/f'{arm}_{seed}.npy',mmap_mode='r')[valid_rows]
            err=abs(p-official).max()
            np.testing.assert_allclose(p,official,rtol=2e-5,atol=5e-5)
            short=rollout(m,b,10,10,dev='cuda')[0]
            prefix=abs(short-p[:,:10]).max()
            assert prefix<5e-5
            records.append([arm,seed,err,prefix])
    pd.DataFrame(records,columns=['arm','seed','archive_max','padding_prefix_max']).to_csv(OUT/'equivalence.csv',index=False)
    np.testing.assert_allclose(b['u'][:,:76],np.load(ARCH/'dev_u.npy',mmap_mode='r')[ids],atol=1e-6)
    np.testing.assert_allclose(b['pos'][:,26:76],rotate(np.load(ARCH/'dev_pos.npy',mmap_mode='r')[ids],b['psi']),atol=2e-5)
    ph=np.load(ARCH/'dev_phase.npy',mmap_mode='r')[ids]
    np.testing.assert_allclose(b['phase'][:,25],ph,atol=1e-6)
    new=pd.read_csv(OUT/'flight.csv.gz').query("arm=='Full' and block_ms==20 and mode=='factual' and ms==1000")
    old=pd.read_csv(HERE.parent/'feasibility/results/mission_rollout.csv').query("model=='step' and ms==1000")
    a=new.set_index(['seed','flight']).sort_index()[AX];b0=old.set_index(['seed','flight']).sort_index()[AX]
    pd.testing.assert_index_equal(a.index,b0.index)
    print('previous per-flight max',np.max(abs(a-b0).values))
    np.testing.assert_allclose(a,b0,rtol=2e-3,atol=2e-4)
    rate=b['y'][:,25:-1]
    yaw=(.02*(rate[:,:,6]*np.sin(rate[:,:,0])+rate[:,:,7]*np.cos(rate[:,:,0]))/np.cos(rate[:,:,1])).cumsum(1)
    pos=.01*np.cumsum(b['y'][:,25:-1,2:5]+b['y'][:,26:,2:5],1)
    rows=[]
    for n in [50,100,200,400]:
        for date,g in r[b['n']>=n].groupby('date'):
            i=g.index;de=yaw[i,n-1]-b['yaw'][i,25+n]
            rows.append([date,n*20,len(i),np.sqrt(np.mean(np.sum((pos[i,n-1]-b['pos'][i,n+25])**2,1))),np.sqrt(np.mean(np.angle(np.exp(1j*de))**2))])
    pd.DataFrame(rows,columns=['date','ms','windows','position','heading']).to_csv(OUT/'label_closure.csv',index=False)
if __name__=='__main__':main()
