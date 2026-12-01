"""Verify archived motion, integrate position and plot one deterministic development window."""
from screen import HERE, EXP, AXES, inputs, array, MODEL
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from two_stage import Predictor, tape

def verify():
    details=[]
    for seed in (17,23,42):
        r,hist,past,controls,v2,exe,res,_=inputs('dev',seed)
        truth=v2+res
        pos=array('dev_pos')[r.index]
        psi=array('dev_psi')[r.index]
        idx=np.flatnonzero(r.flight==r.flight.iloc[0])
        window=idx[len(idx)//2]
        fig,axes=plt.subplots(4,2,figsize=(10,9)) if seed==17 else (None,None)
        for arm in ('V2','direct','predicted','oracle'):
            p=v2 if arm=='V2' else np.load(HERE/f'{arm}_{seed}_dev.npy',mmap_mode='r')
            assert p.shape==truth.shape and np.isfinite(p).all()
            if arm!='V2':
                ck=torch.load(HERE/f'{arm}_{seed}.pt',map_location='cpu',weights_only=False)
                assert ck['steps']==8000
                g=Predictor(*[len(mu) for mu,_ in ck['stats'][:2]])
                g.load_state_dict(ck['state']);g.eval()
                rng=torch.Generator().manual_seed(seed)
                static=torch.randn(2,g.hist.in_features,generator=rng)
                z=torch.randn(2,50,g.time.in_features,generator=rng)
                act=torch.randn(2,50,13,generator=rng) if arm=='oracle' else None
                with torch.inference_mode():
                    out=g(static,z,act)[0][:,:25]
                    z[:,25:]+=10
                    if act is not None:act[:,25:]+=10
                    torch.testing.assert_close(out,g(static,z,act)[0][:,:25],atol=0,rtol=0)
                    n=8
                    static=np.column_stack((hist[:n],past[:n]))
                    lead=np.broadcast_to(np.arange(50,dtype='f4')[None,:,None],(n,50,1))
                    temporal=np.concatenate((tape(controls[:n]),tape(v2[:n]),lead),-1)
                    features=[torch.from_numpy((a-mu)/sd) for a,(mu,sd) in zip([static,temporal,exe[:n]],ck['stats'])]
                    delta=g(*features[:2],features[2] if arm=='oracle' else None)[0]*ck['ys']
                    np.testing.assert_allclose((delta.numpy()+v2[:n]),p[:n],rtol=1e-5,atol=2e-5)
            ned=p[:,:,2:5].copy()
            x,y=ned[:,:,0].copy(),ned[:,:,1].copy()
            ned[:,:,0]=x*np.cos(psi)-y*np.sin(psi)
            ned[:,:,1]=x*np.sin(psi)+y*np.cos(psi)
            diff=np.square(np.cumsum(.02*ned,axis=1)-pos).sum(-1)
            for (date,flight),ii in r.groupby(['date','flight']).indices.items():
                details.append(dict(date=date,flight=flight,seed=seed,arm=arm,
                                    position=np.sqrt(diff[ii].mean()),endpoint=np.sqrt(diff[ii,-1].mean())))
            if seed==17:
                for i,ax in enumerate(axes.flat):
                    ax.plot(np.arange(1,51)*20,p[window,:,i],label=arm,lw=1)
        if seed==17:
            for i,ax in enumerate(axes.flat):
                ax.plot(np.arange(1,51)*20,truth[window,:,i],color='k',label='measured',lw=1.4)
                ax.set_title(AXES[i]+' ('+('rad' if i<2 else 'm/s' if i<5 else 'rad/s')+')')
                ax.set_xlabel('Lead (ms)')
            axes.flat[0].legend(fontsize=7,ncol=2)
            flight_name=r.flight.iloc[window].split("/")[-1]
            fig.suptitle(f'{flight_name} @ {r.t_us.iloc[window]} us (seed 17)')
            fig.tight_layout()
            fig.savefig(HERE/'waveforms.png',dpi=150)
            plt.close(fig)
    frame=pd.DataFrame(details)
    frame.to_csv(HERE/'dev_position_flight.csv.gz',index=False)
    metrics=pd.read_csv(HERE/'dev_flight.csv.gz').merge(frame,validate='many_to_one',
        on=['date','flight','seed','arm'],how='left')
    metrics=metrics.query("horizon=='all' and condition=='all'")
    cols=AXES+['v_vec','w_vec','position','endpoint']
    keyed=metrics.set_index(['date','flight','seed'])
    ref=keyed[keyed.arm=='direct'][cols]
    paired=keyed[cols]-ref.reindex(keyed.index).to_numpy()
    paired['arm']=keyed.arm.values
    assert np.all(paired.query("arm=='direct'")[cols].to_numpy()==0)
    paired.to_csv(HERE/'dev_paired_vs_direct.csv.gz')
    print(frame.groupby(['arm','date','seed'])[['position','endpoint']].mean().groupby('arm').mean())

if __name__=='__main__':
    verify()
