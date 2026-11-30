"""Retrospective archived-origin innovation probe with a matched raw history."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARCH = ROOT.parent / 'mission_output/archive'
frame = pd.read_csv(ARCH / 'train.csv.gz')
y = np.load(ARCH/'train_y.npy', mmap_mode='r')
u = np.load(ARCH/'train_u.npy', mmap_mode='r')
out = []
for fold, held in frame.groupby('fold'):
    pred = np.load(ROOT.parent/f'mission_history_v13/predictions/full_17_fold{fold}.npy')
    err = y[held.index,26:,5:] - pred[:,:,5:]
    index = {(r.flight,r.segment,r.idx): i for i,r in enumerate(held.itertuples())}
    chains = []
    for i,r in enumerate(held.itertuples()):
        seq = [index.get((r.flight,r.segment,r.idx-j)) for j in (30,20,10,0)]
        if None not in seq and np.allclose(np.diff(held.t_us.to_numpy()[seq]),200000,atol=2,rtol=0):
            chains.append(seq)
    seq = np.array(chains)
    ids = seq[:,-1]
    row = held.index.to_numpy()[ids]
    raw = np.concatenate([y[:,:26],u[:,:26]],axis=-1)
    recent = raw[row].reshape(len(ids),-1)
    old = raw[held.index.to_numpy()[seq[:,:3]],:10].reshape(len(ids),-1)
    innov = err[seq[:,:3]][:,:,[0,4,9]].reshape(len(ids),-1)
    target = err[ids]
    for model,x in [('raw',recent),('innovation',innov),('joint',np.column_stack([recent,innov])),('long_raw',np.column_stack([recent,old]))]:
        for day,val in held.iloc[ids].groupby('date').indices.items():
            fit = held.iloc[ids].date.to_numpy()!=day
            mu,sd = x[fit].mean(0),x[fit].std(0).clip(.0001)
            a=(x[fit]-mu)/sd
            b=target[fit].reshape(fit.sum(),-1)
            bias=b.mean(0)
            coef=np.linalg.solve(a.T@a+.001*len(a)*np.eye(a.shape[1]),a.T@(b-bias))
            delta=(((x[val]-mu)/sd)@coef+bias).reshape(-1,50,3)
            for flight,ix in held.iloc[ids[val]].groupby('flight').indices.items():
                rawerr=target[val[ix]]
                for k in range(50):
                    for j,axis in enumerate('pqr'):
                        v=rawerr[:,k,j].astype(float)
                        out.append((model,day,flight,k+1,axis,len(ix),v.sum(),v@v,np.square(v-delta[ix,k,j]).sum()))
df=pd.DataFrame(out,columns='model date flight lead axis n residual_sum raw_sse corrected_sse'.split())
df.to_csv(ROOT/'sparse_by_flight.csv.gz',index=False)
g=df.groupby(['model','axis'])[['raw_sse','corrected_sse']].sum()
print(1-g.corrected_sse/g.raw_sse)
