"""Native-clock phase decomposition of frozen 2 s C1 predictions."""
import sys
import numpy as np
import pandas as pd
from archives import HERE, members, population, predictions
sys.path.insert(0,str(HERE.parent/"periodic_architecture_v3"))
from evaluate import filtered_prediction, trajectory, AXES


def run(pop, smoke=False):
    native,_,_=population(pop)
    ids=pd.read_parquet(native/"windows.parquet")
    models=members().query("arm=='C1' and train_steps==100")
    paths=np.stack([np.load(predictions(pop,r.extra)/(r.id+".npy")) for r in models.itertuples()],axis=2)
    assert paths.shape[2]==15
    blocks=[]
    feature_rows=[]
    band_rows=[]
    win_error=[]
    controls=np.load(native/"u.npy",mmap_mode="r")
    control_scale=np.asarray(__import__("json").loads(members().iloc[0].scale))[6:10]
    for trace,group in ids.groupby("trace"):
        with np.load(native/(trace+".npz")) as z:
            data=dict(z)
        for row in group.itertuples():
            dec=row.decision_us*1e-6
            for j,ch in enumerate("vw"):
                t=data["t"+ch]
                lo,hi=t.searchsorted([dec,dec+2],"right")
                sl=slice(lo,hi)
                tau=t[sl]-dec
                phi=data["phi"+ch][sl]
                raw=data["raw"+ch]
                y=raw[sl,None]
                pred=trajectory(paths,row.Index,j,(tau*50).clip(0,100))
                slow,mean=filtered_prediction(t,raw,data["left"+ch][sl],lo,hi,pred,dec,data["pub"+ch],np.ones(len(phi),bool))
                np.testing.assert_allclose(mean,data["avg"+ch][sl],atol=2e-6)
                design=np.column_stack([fn(k*phi) for k in (1,2,3) for fn in (np.cos,np.sin)])
                # Fit the observed and predicted within-beat signals on identical native samples.
                signals=np.concatenate([y-mean[:,None],pred-slow],axis=1)
                coef=np.linalg.lstsq(design,signals.reshape(len(phi),-1),rcond=None)[0].reshape(6,16,3)
                harmonic=design@(coef[:,1:]-coef[:,:1]).reshape(6,-1)
                h=harmonic.reshape(pred.shape)
                s=slow-mean[:,None]
                e=pred-y
                r=e-s-h
                terms=np.stack([e*e,s*s,h*h,r*r,2*s*h,2*s*r,2*h*r],axis=-1)
                np.testing.assert_allclose(terms[...,0],terms[...,1:].sum(-1),atol=1e-11)
                amplitude=np.hypot(coef[::2],coef[1::2])
                angle=np.arctan2(coef[1::2],coef[::2])
                delta=angle[:,1:]-angle[:,:1]
                band_rows.append((row.flight,j,np.abs(amplitude[:,1:]-amplitude[:,:1]),1-np.cos(delta)))
                if row.Index==0 and not smoke:
                    import matplotlib.pyplot as plt
                    fig,axs=plt.subplots(3,1,figsize=(9,6),layout="constrained")
                    for a,ax in enumerate(axs):
                        ax.plot(tau,raw[sl,a],color="black",label="observed")
                        for m,model in enumerate(models.itertuples()):
                            if model.seed==17:ax.plot(tau,pred[:,m,a],alpha=.7,label=model.model)
                        ax.set_ylabel(AXES[3*j+a])
                    axs[0].legend(ncol=3)
                    axs[-1].set_xlabel("Time from origin (s)")
                    fig.savefig(HERE/f"{pop}_{ch}_window0.pdf")
                    plt.close(fig)
                crosses=np.arange(np.ceil(phi[0]/(2*np.pi)),np.floor(phi[-1]/(2*np.pi))+1)*2*np.pi
                periods=np.diff(np.interp(crosses,phi,tau))
                phase_grid=crosses[:-1,None]+np.arange(32)*2*np.pi/32
                for a in range(3):
                    within=signals[:,0,a]
                    waves=np.interp(phase_grid,phi,within) if len(periods) else np.empty((0,32))
                    corr=[np.corrcoef(x,y)[0,1] for x,y in zip(waves,waves[1:]) if min(x.std(),y.std())>0]
                    fitted=design@coef[:,0,a]
                    feature_rows.append((row.flight,row.window,AXES[3*j+a],np.mean(fitted**2)/max(1e-16,np.mean(within**2)),np.mean(corr) if corr else np.nan,periods.std()/periods.mean() if len(periods)>1 else np.nan,np.ptp(mean[:,a]),np.linalg.norm(np.ptp(controls[row.Index],axis=0)/control_scale)))
                    win_error.append(terms[:,:,a,0].mean(0))
                for lower,upper in ((0,.2),(.2,.5),(.5,1),(1,2),(0,2)):
                    values=terms[(tau>lower)&(tau<=upper+1e-10)].mean(0)
                    blocks.append((row.flight,row.window,j,lower,upper,values))
            if smoke:return
    features=pd.DataFrame(feature_rows,columns=["flight","window","axis","strength","stability","period_cv","slow_range","control_range"])
    features[models.id.tolist()]=np.stack(win_error)
    features.to_parquet(HERE/(pop+"_windows.parquet"),index=False)
    harmonics=[]
    for flight in ids.flight.unique():
        for j in range(2):
            records=[b for b in band_rows if b[:2]==(flight,j)]
            if not records:continue
            for metric,k in (("amplitude_mae",2),("phase_cosine_loss",3)):
                values=np.mean([b[k] for b in records],axis=0)
                for order,m,a in np.ndindex(values.shape):
                    harmonics.append((flight,AXES[3*j+a],models.iloc[m].id,order+1,metric,values[order,m,a]))
    pd.DataFrame(harmonics,columns=["flight","axis","member","order","metric","value"]).to_parquet(HERE/(pop+"_harmonics.parquet"))
    keys=["flight","window","group","start","end"]
    index=pd.DataFrame([b[:-1] for b in blocks],columns=keys)
    arr=np.stack([b[-1] for b in blocks])
    outputs=[]
    for j in range(2):
        use=index.group==j
        for m,model in enumerate(models.itertuples()):
            for a in range(3):
                frame=index.loc[use,keys].reset_index(drop=True).assign(model=model.model,seed=model.seed,axis=AXES[3*j+a])
                frame[["total","slow","harmonic","residual","slow_harmonic","slow_residual","harmonic_residual"]]=arr[use,m,a]
                outputs.append(frame.groupby(["flight","model","seed","axis","start","end"]).mean(numeric_only=True).drop(columns="group"))
    pd.concat(outputs).reset_index().to_parquet(HERE/(pop+"_components.parquet"),index=False)


if __name__=="__main__":
    run(sys.argv[1],len(sys.argv)>2)
