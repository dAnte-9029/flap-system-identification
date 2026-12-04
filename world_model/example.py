"""Representative four-second example selected by measured heading excursion only."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from frozen import load,rollout
from mission_windows import collect,OUT

def main():
    r,b=collect('dev',200,4)
    eligible=np.flatnonzero(b['n']>=200)
    turn=np.max(abs(np.unwrap(b['yaw'][eligible,25:],axis=1)),1)
    i=eligible[np.argmin(abs(turn-np.median(turn)))]
    b={k:x[i:i+1] for k,x in b.items()}
    m=load('Full',17).cuda()
    t=np.arange(1,201)*.02
    fig,ax=plt.subplots(3,1,figsize=(8,6),layout='constrained')
    ax[0].plot(t,b['u'][0,26:,0],label='roll (rad)')
    ax[0].plot(t,b['u'][0,26:,1],label='pitch (rad)')
    ax[0].plot(t,b['u'][0,26:,2],label='thrust (normalized)')
    ax[1].plot(t,b['y'][0,26:,2],color='black',label='logged')
    gt=b['pos'][0,25:]
    ax[2].plot(gt[:,0],gt[:,1],color='black',label='logged')
    for block in [10,25]:
        p=rollout(m,b,block,200,dev='cuda')[0][0]
        pos=.01*np.cumsum(p[:,2:4]+np.concatenate([b['y'][0,25:26,2:4],p[:-1,2:4]],0),0)
        label=f'{20*block} ms block'
        ax[1].plot(t,p[:,2],label=label)
        ax[2].plot(pos[:,0],pos[:,1],label=label)
    ax[0].set(ylabel='PX4 references',xlabel='Time (s)')
    ax[1].set(ylabel='Forward velocity (m/s)',xlabel='Time (s)')
    ax[2].set(ylabel='Right displacement (m)',xlabel='Forward displacement (m)',aspect='equal')
    for a in ax:a.legend(ncol=3,fontsize=8)
    fig.savefig(OUT/'example.png',dpi=150)
    print(r.loc[i,['date','flight','t_us']].to_dict())
if __name__=='__main__':main()
