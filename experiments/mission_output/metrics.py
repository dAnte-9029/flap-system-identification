"""Physical metrics and frozen data access. No device required."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
ARCH=ROOT/'archive'
RESULT=ROOT/'results'
AXES=['roll','pitch','v_frame_x','v_frame_y','vD','p','q','r']
SEEDS=(17,23,42)
MODELS=('P0','P2','TransformerD1','TransformerD2','M5','M6')

def array(key):
    return np.load(ARCH/f'{key}.npy',mmap_mode='r')

def roster(split):
    return pd.read_csv(ARCH/f'{split}.csv.gz')

def score(pred,split,frame,name,seed,base=None):
    """Frame index refers to archive rows, prediction rows follow frame order."""
    y,pos,psi=[array(f'{split}_{k}') for k in ('y','pos','psi')]
    out=[]
    for (date,flight),ii in frame.groupby(['date','flight']).indices.items():
        ix=frame.index.to_numpy()[ii]
        p=pred[ii]
        obs=y[ix,26:]
        e=p-obs
        v=p[:,:,2:5].copy()
        c=np.cos(psi[ix]);s=np.sin(psi[ix])
        vx=v[:,:,0].copy()
        v[:,:,0]=vx*c-v[:,:,1]*s
        v[:,:,1]=vx*s+v[:,:,1]*c
        ep=np.cumsum(.02*v,axis=1)-pos[ix]
        for horizon,sl in [('wave',slice(None)),('200ms',slice(9,10)),('500ms',slice(24,25)),('1s',slice(49,50))]:
            mse=(e[:,sl]**2).mean((0,1),dtype='f8')
            row=dict(model=name,seed=seed,date=date,flight=flight,n=len(ii),horizon=horizon,
                     **dict(zip(AXES,np.sqrt(mse))),v_vec=np.sqrt(mse[2:5].sum()),
                     w_vec=np.sqrt(mse[5:].sum()),position_vec=np.sqrt((ep[:,sl]**2).sum(-1).mean(dtype='f8')))
            if base is not None:
                residual=obs[:,sl]-base[ii,sl]
                var=residual.var((0,1),dtype='f8')
                for a,m,vv in zip(AXES,mse,var):
                    row['r2_'+a]=1-m/max(vv,1e-15)
            out.append(row)
    return out

def summaries(df):
    cols=AXES+['v_vec','w_vec','position_vec']
    days=df.groupby(['model','seed','horizon','date'])[cols].mean().reset_index()
    return days,days.groupby(['model','horizon'])[cols].mean().reset_index()
