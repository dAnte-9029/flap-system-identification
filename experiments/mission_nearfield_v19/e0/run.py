"""Paired deterministic splices of archived physical-unit forecasts. No fitting."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]
V18=EXP/'mission_dynamics_v18'
sys.path.insert(0,str(V18/'axes'))
from local import AXES, SEEDS, V2, array, roster, prediction, kinematics

SOURCES=('direct','propagation','rate_direct','rate_propagation')
RANGES={'all':(0,50),'near':(0,10),'20-100':(0,5),'120-200':(5,10),'220-500':(10,25),
        '520-1000':(25,50),'20':(0,1),'100':(4,5),'120':(5,6),'200':(9,10),'220':(10,11),'1000':(49,50)}
METRICS=AXES+['speed','rate','position','position_horizontal','closure_roll','closure_pitch']+['inc_'+a for a in AXES]


def predicted_displacement(pred,psi):
    c,s=np.cos(psi),np.sin(psi)
    x,y,z=np.moveaxis(pred[:,:,2:5],-1,0)
    vel=np.stack([x*c-y*s,x*s+y*c,z],axis=-1)
    return .02*np.cumsum(vel,axis=1)


def evaluate(pred,true_y,displacement,psi,ranges=None):
    whole=np.concatenate([true_y[:,:1],pred],1)
    err=pred-true_y[:,1:]
    change=np.diff(whole,axis=1)
    increments=change-np.diff(true_y,axis=1)
    omega=kinematics(whole)
    closure=change[:,:,:2]-.01*(omega[:,1:]+omega[:,:-1])
    position=predicted_displacement(pred,psi)-displacement
    # Every result is first a within-flight physical RMSE.
    squared=np.concatenate([
        err**2,(err[:,:,2:5]**2).sum(2,keepdims=True),(err[:,:,5:]**2).sum(2,keepdims=True),
        (position**2).sum(2,keepdims=True),(position[:,:,:2]**2).sum(2,keepdims=True),
        closure**2,increments**2],axis=-1)
    return {key:np.sqrt(squared[:,lo:hi].mean((0,1),dtype=float)) for key,(lo,hi) in (ranges or RANGES).items()}


def variants(base,correction,sources):
    yield 'V2',base
    for name,axes,cut in [('att200',slice(0,2),10),('vel200',slice(2,5),10),
                          ('five200',slice(0,5),10),('eight_full',slice(None),50)]:
        p=base.copy()
        p[:,:cut,axes]+=correction[:,:cut,axes]
        yield name,p
    for src,fore in sources.items():
        for cut in (5,10):
            for mode in ('rates','att_rates','five_rates'):
                p=base.copy()
                p[:,:cut,5:]=fore[:,:cut,5:]
                if mode=='att_rates':
                    p[:,:cut,:2]=fore[:,:cut,:2]
                if mode=='five_rates':
                    p[:,:cut,:5]+=correction[:,:cut,:5]
                yield f'{src}_{cut*20}_{mode}',p


def run(split,seed):
    f=roster(split)
    sources={}
    if split=='dev':
        f=f.query("scope=='new_mission'")
        base=prediction('V2',seed)[f.index]
        for src in SOURCES:
            saved=np.load(V18/'predictions'/f'{src}_{seed}.npy',mmap_mode='r')
            assert len(saved)==len(roster(split))
            sources[src]=saved[f.index]
        file=f'dev_correction_{seed}.npz'
    else:
        base=np.full((len(f),50,8),np.nan,'f4')
        for fold in range(3):
            with np.load(EXP/'mission_angular_v16/predictions'/f'{V2}_fold{fold}.npz') as z:
                np.testing.assert_array_equal(z['rows'],np.flatnonzero(f.fold==fold))
                base[z['rows']]=z['pred']
        assert np.isfinite(base).all()
        file='oof_correction.npz'
    with np.load(V18/'axes'/file) as z:
        np.testing.assert_array_equal(z['rows'],f.index)
        delta=z['causal']
    yy=array(split+'_y')[f.index,25:]
    psi=array(split+'_psi')[f.index]
    pos=array(split+'_pos')[f.index]
    out=[]
    for (date,flight),ix in f.groupby(['date','flight']).indices.items():
        b=base[ix]
        for arm,p in variants(b,delta[ix],{s:arr[ix] for s,arr in sources.items()}):
            if arm not in ('V2','eight_full'):
                cut=10 if arm in ('att200','vel200','five200') else next(c for c in (5,10) if '_'+str(20*c)+'_' in arm)
                np.testing.assert_array_equal(p[:,cut:],b[:,cut:])
            m=evaluate(p,yy[ix],pos[ix],psi[ix])
            out.extend((split,seed,date,flight,arm,band,len(ix),*vals) for band,vals in m.items())
    return pd.DataFrame(out,columns=['split','seed','date','flight','arm','band','windows',*METRICS])


def main():
    parts=[]
    for split,seeds in [('train',[17]),('dev',SEEDS)]:
        for seed in seeds:
            path=HERE/f'{split}_{seed}.parquet'
            df=run(split,seed)
            df.to_parquet(path,index=False)
            parts.append(df)
            print(split,seed,flush=True)
    df=pd.concat(parts,ignore_index=True)
    days=df.groupby(['split','arm','band','seed','date'])[METRICS].mean()
    days.to_parquet(HERE/'days.parquet')
    tab=days.groupby(['split','arm','band']).mean()
    tab.to_csv(HERE/'summary.csv')
    px=df.set_index(['split','arm','band','seed','date','flight'])[METRICS]
    paired=px-px.xs('V2',level='arm')
    paired.to_parquet(HERE/'paired.parquet')
    base=tab.xs('V2',level='arm')
    diff=tab-base
    gain=diff.div(base)*-100
    date=paired.groupby(['split','arm','band','seed','date']).mean()
    groups=['split','arm','band']
    wins=[(obj<0).groupby(groups).sum().stack().rename(label) for label,obj in [
        ('days_won',date.groupby(groups+['date']).mean()),
        ('seeds_won',date.groupby(groups+['seed']).mean()),
        ('flights_won',paired.groupby(groups+['flight']).mean())]]
    table=pd.concat([diff.stack().rename('diff'),gain.stack().rename('gain_pct'),*wins],axis=1)
    table.index.names=groups+['metric']
    table.to_csv(HERE/'paired_summary.csv')
if __name__=='__main__':main()
