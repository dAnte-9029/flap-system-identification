"""Frozen development outputs. Time differences always start at the measured origin."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
sys.path.insert(0, str(EXP / 'mission_output'))
from metrics import array, roster, SEEDS, AXES

BANDS = {'near':(0,10),'mid':(10,25),'late':(25,50),'wave':(0,50),'endpoint':(49,50)}
MODELS = ['V2','P0','P2','V1','M5','TransformerD1','TransformerD2']
V2 = 'HistorySkipDenseHeadPhase'


def prediction(name, seed):
    if name == 'V2':
        return np.load(EXP/'mission_output_v15/predictions'/f'{V2}_{seed}.npy',mmap_mode='r')
    return array(f"dev_{'HistorySkip' if name=='V1' else name}_{seed}")


def rms(x,axis):
    return np.sqrt(np.mean(x*x,axis=axis))


def corr(x,y,axis):
    x=x-x.mean(axis,keepdims=True)
    y=y-y.mean(axis,keepdims=True)
    den=rms(x,axis)*rms(y,axis)
    return np.divide(np.mean(x*y,axis),den,out=np.full_like(den,np.nan),where=den>1e-12)


def kinematics(y):
    # Body FRD rates -> Euler roll and pitch derivatives under 3-2-1 convention.
    phi,theta,p,q,r=y[...,0],y[...,1],y[...,5],y[...,6],y[...,7]
    return np.stack([p+np.tan(theta)*(q*np.sin(phi)+r*np.cos(phi)),
                     q*np.cos(phi)-r*np.sin(phi)],-1)


def extract(y,pred,threshold):
    e=pred[:,1:]-y[:,1:]
    d=np.diff(y,axis=1)
    dh=np.diff(pred,axis=1)
    valid=np.abs(d)>threshold
    previous_error=pred[:,:-1]-y[:,:-1]
    ke=kinematics(pred)
    kt=kinematics(y)
    kerr=dh[:,:,:2]-.01*(ke[:,1:]+ke[:,:-1])
    ktrue=d[:,:,:2]-.01*(kt[:,1:]+kt[:,:-1])
    slices=[(i,i+1,f'{20*(i+1)}') for i in range(50)]+[(a,b,key) for key,(a,b) in BANDS.items()]
    out=[]
    for lo,hi,label in slices:
        ix=np.s_[:,lo:hi]
        z,t,p=e[ix],y[:,1:][ix],pred[:,1:][ix]
        de=dh[ix]-d[ix]
        active=valid[ix].sum((0,1))
        hit=((d[ix]*dh[ix]>0)&valid[ix]).sum((0,1))
        rm=rms(z,(0,1))
        n=z.size//8
        vals=dict(rmse=rm,bias=z.mean((0,1)),increment_rmse=rms(de,(0,1)),
                  direction=np.divide(hit,active,out=np.full(8,np.nan),where=active>0),
                  direction_n=active,delta_corr=corr(d[ix],dh[ix],(0,1)),
                  previous_state_delta_error_corr=corr(previous_error[ix],de,(0,1)))
        if hi-lo>1:
            sd_t=t.std(1)
            sd_p=p.std(1)
            vals['amplitude_ratio']=np.sqrt((sd_p**2).mean(0)/(sd_t**2).mean(0))
            # Per-window temporal variance after removing each waveform's own offset.
            vals['centered_wave_rmse']=rms(z-z.mean(1,keepdims=True),(0,1))
        for j,ax in enumerate(AXES):
            row=dict(axis=ax,horizon=label,n=n,**{k:v[j] for k,v in vals.items()})
            if j<2:
                row.update(kinematic_rmse=rms(kerr[ix][:,:,j],(0,1)),observed_kinematic_rmse=rms(ktrue[ix][:,:,j],(0,1)))
            out.append(row)
    return out


def aggregate(df,keys):
    metrics=['rmse','bias','increment_rmse','direction','delta_corr','previous_state_delta_error_corr',
             'amplitude_ratio','centered_wave_rmse','kinematic_rmse','observed_kinematic_rmse']
    d=df.groupby(['model','seed','date',*keys])[metrics].mean().reset_index()
    return d,d.groupby(['model',*keys])[metrics].mean().reset_index()



def paired_baselines(df):
    keys=['seed','date','flight','axis','horizon']
    metrics=['rmse','increment_rmse','direction']
    part=df[df.horizon.isin(BANDS)]
    v2=part[part.model=='V2'][keys+metrics]
    pair=part[part.model!='V2'].merge(v2,on=keys,validate='many_to_one',suffixes=('_base','_v2'))
    for m in metrics:
        pair[m+'_difference']=pair[m+'_v2']-pair[m+'_base']
    cols=['model',*keys,*[m+'_difference' for m in metrics]]
    pair[cols].to_parquet(HERE/'paired_baselines.parquet',index=False)


def main():
    # Estimate a descriptive deadband on 20ms differences in training history.
    y=array('train_y')
    threshold=np.quantile(np.abs(np.diff(y[:,:26],axis=1)),.25,axis=(0,1))
    pd.DataFrame(dict(axis=AXES,train_q25_abs_20ms=threshold)).to_csv(HERE/'threshold.csv',index=False)
    r=roster('dev').query("scope=='new_mission'")
    yy=array('dev_y')
    out=[]
    for name in MODELS:
        for seed in SEEDS:
            pp=prediction(name,seed)
            for (day,flight),frame in r.groupby(['date','flight']):
                i=frame.index
                real=np.asarray(yy[i,25:],dtype=float)
                pred=np.concatenate([real[:,:1],pp[i]],1)
                out.extend(dict(model=name,seed=seed,date=day,flight=flight,**row) for row in extract(real,pred,threshold))
        print(name,flush=True)
        if name=='V2':
            summary=aggregate(pd.DataFrame(out),['axis','horizon'])[1]
            summary.query("horizon in ['near','mid','late']").to_csv(HERE/'v2_local.csv',index=False)
    df=pd.DataFrame(out)
    df.to_parquet(HERE/'local_flights.parquet',index=False)
    date,total=aggregate(df,['axis','horizon'])
    date.to_parquet(HERE/'local_dates.parquet',index=False)
    total.to_csv(HERE/'local_summary.csv',index=False)
    paired_baselines(df)
    import matplotlib.pyplot as plt
    # First flight/date in sorted roster; center window by time, selected without error metrics.
    _, first_flight = next(iter(r.groupby(['date','flight'],sort=True)))
    f=first_flight.sort_values('t_us')
    i=f.index[len(f)//2]
    fig,axes=plt.subplots(4,2,figsize=(10,10),sharex=True,layout='constrained')
    for j,ax in enumerate(axes.flat):
        ax.plot(np.arange(51)*.02,yy[i,25:,j],color='black',label='Observed')
        for n in ('P0','M5','V2'):
            ax.plot(np.arange(1,51)*.02,prediction(n,17)[i,:,j],label=n)
        ax.set_title(AXES[j]);ax.set_ylabel(('rad','rad','m/s','m/s','m/s','rad/s','rad/s','rad/s')[j]);ax.grid(alpha=.25)
    axes[0,0].legend(ncol=2)
    for ax in axes[-1]:ax.set_xlabel('Lead (s)')
    fig.suptitle(f"{r.loc[i,'flight']} · origin {r.loc[i,'t_us']} µs · seed 17",fontsize=10)
    fig.savefig(HERE/'wave.png',dpi=160)

if __name__=='__main__':main()
