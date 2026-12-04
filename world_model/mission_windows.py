"""Contiguous support is the union of admitted intervals within each Mission segment."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]/'mission-history-mechanism-v21/experiments'
GRID=HERE.parents[1]/'mission-cross-date-v9/experiments/mission_cross_date/.cache'
ARCH=SRC/'mission_output/archive'
OUT=HERE/'results'
AX=['roll','pitch','vx','vy','vD','p','q','r']
sys.path.insert(0,str(SRC/'mission_cross_date'))
from support import physical,angles,rotate

def roster(split):
    r=pd.read_csv(ARCH/(split+'.csv.gz'))
    if split=='dev': r=r.query("scope=='new_mission'")
    assert (r['mode']==3).all() and (r.reason=='admitted').all()
    return r

def collect(split,max_n,per_flight=None,stride=1):
    r=roster(split)
    select=(r.iloc[::stride] if per_flight is None else r.loc[np.concatenate(
        [g.index[np.linspace(0,len(g)-1,min(per_flight,len(g)),dtype=int)] for _,g in r.groupby('flight')])])
    rows=[]; packet={k:[] for k in ('y','yaw','u','phase','pos','n','psi')}
    for (key,seg),g in r.groupby(['key','segment']):
        chosen=select[(select.key==key)&(select.segment==seg)]
        if chosen.empty: continue
        with np.load(GRID/(key+'.npz')) as z:
            c={k:z[k] for k in ('q','vel','rates','ref','time','phase','pos')}
        ok=np.zeros(len(c['q'])+1,int)
        np.add.at(ok,g.idx-26,1);np.add.at(ok,g.idx+51,-1)
        mask=ok.cumsum()[:-1]>0
        bad=np.r_[np.flatnonzero(~mask),len(mask)]
        i=chosen.idx.to_numpy()
        n=np.minimum(max_n,bad[bad.searchsorted(i)]-1-i)
        assert (n>=50).all()
        off=np.arange(-25,max_n+1)
        idx=i[:,None]+np.minimum(off,n[:,None])
        np.testing.assert_array_equal(c['time'][idx]-chosen.t_us.to_numpy()[:,None],20000*np.minimum(off,n[:,None]))
        psi=angles(c['q'][i])[2][:,None]
        y,yaw=physical(c,idx,psi)
        pos=rotate(c['pos'][idx]-c['pos'][i,None],psi)
        for k,x in dict(y=y,yaw=yaw-psi,u=c['ref'][idx-1],phase=c['phase'][idx],pos=pos,n=n,psi=psi).items():
            packet[k].append(x.astype('f4') if k!='n' else x)
        rows.append(chosen)
    return pd.concat(rows).reset_index(names='archive_row'),{k:np.concatenate(v) for k,v in packet.items()}

class Support:
    def __init__(self):
        h=np.load(ARCH/'train_y.npy',mmap_mode='r')[:,25]
        u=np.load(ARCH/'train_u.npy',mmap_mode='r')[:,26]
        x=np.column_stack([h,u]);self.scale=x.std(0).clip(.001)
        x=x/self.scale
        r=roster('train')
        self.tree=cKDTree(x)
        # Five deterministic flight folds solely for training-support calibration.
        folds=pd.factorize(r.flight,sort=True)[0]%5
        d=np.empty(len(x))
        for k in range(5): d[folds==k]=cKDTree(x[folds!=k]).query(x[folds==k])[0]
        self.limit=np.quantile(d,.99)
        self.us=u.std(0)
    def outside(self,x):
        shape=x.shape[:-1];x=x.reshape(-1,x.shape[-1])
        good=np.isfinite(x).all(1);d=np.full(len(x),np.inf)
        d[good]=self.tree.query(x[good]/self.scale)[0]
        return (d>self.limit).reshape(shape)
