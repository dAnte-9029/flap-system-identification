"""Signed physical error decompositions for frozen and newly trained full velocity trajectories."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.fft import dct,idct
from position_loss import DT, local_displacement, fit_position_scale
HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]
V18=EXP/'mission_dynamics_v18'
sys.path.insert(0, str(V18/'axes'))
from local import prediction, array, roster

BASE=('V2','direct','propagation','rate_direct','rate_propagation','causal')
BANDS={'20-100':(0,5),'120-200':(5,10),'220-500':(10,25),'520-1000':(25,50),'wave':(0,50),'endpoint':(49,50)}
LABEL=('vx','vy','vD')


def integrate(x):
    return DT*np.cumsum(x,axis=1)


def corr(x,y):
    a=x-x.mean(0)
    b=y-y.mean(0)
    den=np.sqrt(np.mean(a*a,axis=0)*np.mean(b*b,axis=0))
    return np.divide(np.mean(a*b,axis=0),den,out=np.zeros_like(den),where=den>0)


def read(name,seed,rows):
    if name=='V2':
        return prediction('V2',seed)[rows,:,2:5]
    if name=='causal':
        z=np.load(V18/'axes'/f'dev_correction_{seed}.npz')
        np.testing.assert_array_equal(rows,z['rows'])
        return prediction('V2',seed)[rows,:,2:5]+z['causal'][:,:,2:5]
    root=V18 if name in BASE else HERE.parent
    p=np.load(root/'predictions'/f'{name}_{seed}.npy',mmap_mode='r')
    if len(p)==len(roster('dev')):
        return p[rows,:,2:5]
    if len(p)==len(rows):
        return p[:,:,2:5]
    raise ValueError(f'Unsupported archive shape {p.shape}')


def compute(v,truth,disp,ref):
    error=v-truth
    closure=integrate(truth)-disp
    path=integrate(error)
    total=path+closure
    diag=DT*DT*np.cumsum(error**2,axis=1)
    low=dct(error,axis=1,norm='ortho')
    low[:,5:]=0  # 50-step DCT-II at 50 Hz: modes 0 through 4 span 0–2 Hz
    low=idct(low,axis=1,norm='ortho')
    lowpath=integrate(low)
    diff=v-ref
    terms=dict(position_mse=total**2,integrated_velocity_mse=path**2,closure_mse=closure**2,
               twice_closure_product=2*closure*path,diagonal=diag,off_diagonal=path**2-diag,
               low_velocity_mse=low**2,low_path_mse=lowpath**2,fast_path_mse=(path-lowpath)**2,
               twice_fast_low_path=2*(path-lowpath)*lowpath,velocity_mse=error**2,velocity_bias=error,
               path_bias=path,position_bias=total)
    # Additive identities hold before aggregation and within each axis.
    np.testing.assert_allclose(total**2,terms['diagonal']+terms['off_diagonal']+terms['closure_mse']+
                              terms['twice_closure_product'],atol=1e-10)
    components=[];segments=[]
    for name,(a,b) in BANDS.items():
        sl=slice(a,b)
        summary={k:t[:,sl].mean((0,1)) for k,t in terms.items()}
        low_rms=np.sqrt((low[:,sl]**2).mean(1))
        position_rms=np.sqrt((total[:,sl]**2).mean(1))
        summary['window_low_position_corr']=corr(low_rms,position_rms)
        for j,axis in enumerate(LABEL):
            components.append(dict(band=name,axis=axis,**{k:val[j] for k,val in summary.items()}))
        vectors={k:float(value.sum()) for k,value in summary.items() if k not in ('window_low_position_corr','velocity_bias','position_bias','path_bias')}
        vectors.update(position_rmse=np.sqrt(vectors['position_mse']),velocity_rmse=np.sqrt(vectors['velocity_mse']),
                       measured_closure_rmse=np.sqrt(vectors['closure_mse']),integrated_velocity_rmse=np.sqrt(vectors['integrated_velocity_mse']),
                       window_low_position_corr=float(corr(np.linalg.norm(low_rms,axis=-1),np.linalg.norm(position_rms,axis=-1))))
        components.append(dict(band=name,axis='vector',**vectors))
        # Allocate each window's integrated error (incl. interaction with measured closure) by source interval.
        # The signed contributions plus closure_mse recover position_mse exactly.
        reference_error=integrate(ref-truth)+closure
        contribution_sum=0.
        for src,(l,r) in list(BANDS.items())[:4]:
            mask=((np.arange(50)>=l)&(np.arange(50)<r))[None,:,None]
            x=integrate(mask*error)[:,sl]
            dx=integrate(mask*diff)[:,sl]
            delta_total=integrate(diff)[:,sl]
            q=(x*(path[:,sl]+2*closure[:,sl])).mean((0,1))
            contribution_sum+=q
            delta_q=(dx*(2*reference_error[:,sl]+delta_total)).mean((0,1))
            for j,axis in enumerate(LABEL):
                segments.append(dict(band=name,source=src,axis=axis,allocation=q[j],
                    mean_delta_offset=dx[:,:,j].mean(),rms_delta_offset=np.sqrt(np.square(dx[:,:,j]).mean()),
                    delta_position_mse_vs_v2=delta_q[j]))
        np.testing.assert_allclose(contribution_sum+summary['closure_mse'],summary['position_mse'],atol=1e-10)
    lags=[]
    # Pooled within-flight pair Pearson, retaining window and lag identity. No cross-window pairs.
    slow=np.fft.rfft(error,n=100,axis=1)
    raw=np.fft.irfft(np.sum(slow*slow.conj(),axis=0),n=100,axis=0)[:50]
    def cumulative_moment(values):
        return np.vstack((np.zeros((1,3)),np.cumsum(values.sum(0),axis=0)))
    first=cumulative_moment(error)
    second=cumulative_moment(error**2)
    for lag in range(1,50):
        count=len(error)*(50-lag)
        prod=raw[lag]/count
        a=first[50-lag]/count
        b=(first[-1]-first[lag])/count
        va=np.maximum(second[50-lag]/count-a*a,0)
        vb=np.maximum((second[-1]-second[lag])/count-b*b,0)
        pearson=(prod-a*b)/np.maximum(np.sqrt(va*vb),1e-16)
        for j,axis in enumerate(LABEL):
            lags.append(dict(lag_ms=20*lag,axis=axis,pearson=pearson[j],uncentered=prod[j]))
    return components,segments,lags


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('models',nargs='*',default=list(BASE))
    parser.add_argument('--seeds',nargs='+',type=int,default=[17,23,42])
    parser.add_argument('--tag',default='frozen')
    args=parser.parse_args()
    frame=roster('dev').query("scope=='new_mission'")
    rows=frame.index.to_numpy()
    truth=array('dev_y')[rows,26:,2:5]
    disp=local_displacement(array('dev_pos')[rows],array('dev_psi')[rows])
    tables=[[],[],[]]
    for seed in args.seeds:
        ref=read('V2',seed,rows)
        for name in args.models:
            v=read(name,seed,rows)
            for (date,flight),ii in frame.groupby(['date','flight']).indices.items():
                results=compute(*[item[ii].astype('f8') for item in (v,truth,disp,ref)])
                for table,records in zip(tables,results):
                    table.extend(dict(model=name,seed=seed,date=date,flight=flight,**row) for row in records)
            print(seed,name,flush=True)
    for table,kind,groups in zip(tables,['components','segments','lags'],[['axis','band'],['axis','band','source'],['axis','lag_ms']]):
        data=pd.DataFrame(table)
        data.to_parquet(HERE/f'{args.tag}_{kind}_flight.parquet',index=False)
        keys=['model',*groups]
        days=data.drop(columns='flight').groupby(keys+['seed','date']).mean(numeric_only=True)
        days.to_parquet(HERE/f'{args.tag}_{kind}_day.parquet')
        days.groupby(keys).mean().to_csv(HERE/f'{args.tag}_{kind}.csv')
    train=roster('train')
    scale=fit_position_scale(local_displacement(array('train_pos'),array('train_psi')),array('train_y')[:,25,2:5])
    print('train-only scale',scale,'windows',len(train),flush=True)

if __name__=='__main__':
    main()
