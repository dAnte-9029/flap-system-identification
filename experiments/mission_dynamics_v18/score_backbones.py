"""Physical paired metrics at common absolute leads on the frozen development roster."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'mission_angular_v16'))
import v16
from support import rotate

MODELS = ['P0', 'V2', 'direct', 'propagation', 'rate_direct', 'rate_propagation']
METRICS = [*v16.AXES, 'speed', 'rate', 'position']
RANGES = {'all':(0,50), '20-100':(0,5), '120-200':(5,10), '220-500':(10,25), '520-1000':(25,50)}
RANGES.update({str(20*k):(k-1,k) for k in range(1,51)})


def load_prediction(name, seed, ids):
    if name in ('P0','V2'):
        return v16.archived('P0' if name=='P0' else v16.AB_PHASE,seed)[ids]
    return np.load(HERE/'predictions'/f'{name}_{seed}.npy', mmap_mode='r')[ids]


def main():
    roster=v16.roster('dev')
    ids=np.flatnonzero(roster.scope=='new_mission')
    frame=roster.iloc[ids].reset_index(drop=True)
    motion=v16.array('dev_y')[ids,25:]
    pos=v16.array('dev_pos')[ids]
    psi=v16.array('dev_psi')[ids]
    records,local=[],[]
    seeds=v16.SEEDS
    assert seeds
    units=['rad']*2+['m/s']*3+['rad/s']*3
    fig,axes=plt.subplots(4,2,figsize=(11,10),sharex=True)
    # Fixed window at chronological midpoint of the middle development flight.
    groups=list(frame.groupby(['date','flight'],sort=True).indices.values())
    flight=groups[len(groups)//2]
    i=flight[len(flight)//2]
    t=np.arange(1,51)*.02
    for seed in seeds:
        for name in MODELS:
            pred=load_prediction(name,seed,ids)
            err2=(pred-motion[:,1:])**2
            dtrue=np.diff(motion,axis=1)
            dpred=np.diff(np.concatenate([motion[:,:1],pred],axis=1),axis=1)
            der2=(dpred-dtrue)**2
            pos2=((.02*rotate(pred[:,:,2:5],-psi)).cumsum(1)-pos)**2
            if seed==17:
                for a,ax in enumerate(axes.flat):
                    if name=='P0':
                        ax.plot(t,motion[i,1:,a],color='black',label='measured')
                    if name in ('V2','rate_propagation','rate_direct'):
                        ax.plot(t,pred[i,:,a],label=name,alpha=.8)
                    ax.set_title(f'{v16.AXES[a]} ({units[a]})')
            for (date,f),ii in frame.groupby(['date','flight']).indices.items():
                for label,(lo,hi) in RANGES.items():
                    axes_rmse=np.sqrt(err2[ii,lo:hi].mean((0,1),dtype='f8'))
                    key=(name,seed,date,f,label,len(ii))
                    records.append((*key,*axes_rmse,np.linalg.norm(axes_rmse[2:5]),
                                    np.linalg.norm(axes_rmse[5:]),np.sqrt(pos2[ii,lo:hi].sum(-1).mean(dtype='f8'))))
                    if '-' in label or label=='all':
                        local.append((*key,*np.sqrt(der2[ii,lo:hi].mean((0,1),dtype='f8'))))
    key=['arm','seed','date','flight','range','windows']
    out=HERE/'results'
    df=pd.DataFrame(records,columns=key+METRICS)
    df.to_parquet(out/'flight.parquet',index=False)
    delta=df.set_index(key[:-1])[METRICS]
    delta.sub(delta.xs('V2',level='arm')).to_parquet(out/'paired_vs_v2.parquet')
    days=df.groupby(['arm','seed','date','range'])[METRICS].mean()
    days.to_csv(out/'days.csv.gz')
    days.groupby(['arm','range']).mean().to_csv(out/'summary.csv')
    pd.DataFrame(local,columns=key+v16.AXES).to_parquet(out/'local_increment.parquet',index=False)
    axes.flat[0].legend(fontsize=8)
    axes[-1,0].set_xlabel('lead (s)')
    fig.suptitle(f'{Path(frame.flight[i]).name}, origin {frame.t_us[i]} us, seed 17')
    fig.tight_layout()
    fig.savefig(HERE/'figures'/'prediction.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    main()
