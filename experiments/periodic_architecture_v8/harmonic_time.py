"""Prefix-only harmonic amplitude and phase on windows spanning at least two cycles."""
from decomposition import *
from evidence import paired,effects
for pop in ("development","historical_holdout"):
    native,_,_=population(pop)
    ids=pd.read_parquet(native/"windows.parquet")
    models=members().query("arm=='C1' and train_steps==100")
    paths=np.stack([np.load(predictions(pop,r.extra)/(r.id+".npy")) for r in models.itertuples()],axis=2)
    results=[]
    for (flight,trace),group in ids.groupby(["flight","trace"]):
        with np.load(native/(trace+".npz")) as z:data=dict(z)
        sums={}
        hits={}
        for row in group.itertuples():
            dec=row.decision_us*1e-6
            for j,ch in enumerate("vw"):
                t=data["t"+ch]
                lo,hi=t.searchsorted([dec,dec+2],"right")
                tau=t[lo:hi]-dec
                phi=data["phi"+ch][lo:hi]
                x=data["raw"+ch]
                p=trajectory(paths,row.Index,j,(tau*50).clip(0,100))
                slow,mean=filtered_prediction(t,x,data["left"+ch][lo:hi],lo,hi,p,dec,data["pub"+ch],np.ones(len(phi),bool))
                signals=np.concatenate([x[lo:hi,None]-mean[:,None],p-slow],1)
                design=np.column_stack([fn(k*phi) for k in (1,2,3) for fn in (np.cos,np.sin)])
                for end in (.5,1,2):
                    mask=tau<=end+1e-10
                    if np.ptp(phi[mask])<4*np.pi:continue
                    coef,_,rank,_=np.linalg.lstsq(design[mask],signals[mask].reshape(mask.sum(),-1),rcond=None)
                    if rank<6:continue
                    coef=coef.reshape(3,2,16,3)
                    angle=np.arctan2(coef[:,1],coef[:,0])
                    amp=np.linalg.norm(coef,axis=1)
                    phase=np.abs(np.angle(np.exp(1j*(angle[:,1:]-angle[:,:1]))))*180/np.pi
                    errors=np.stack([abs(amp[:,1:]-amp[:,:1]),phase])
                    key=j,end
                    sums[key]=sums.get(key,0)+errors
                    hits[key]=hits.get(key,0)+1
        for (j,end),total in sums.items():
            for k,name in enumerate(("amplitude_mae","circular_phase_mae_deg")):
                for order,m,a in np.ndindex(total.shape[1:]):
                    results.append((flight,AXES[3*j+a],end,models.iloc[m].model,models.iloc[m].seed,order+1,name,hits[j,end],total[k,order,m,a]))
    cols=["flight","axis","end","model","seed","order","metric"]
    df=pd.DataFrame(results,columns=cols+["windows","total"]).groupby(cols).sum().reset_index()
    df["error"]=df.total/df.windows
    df.drop(columns="total").to_parquet(HERE/(pop+"_harmonic_time.parquet"),index=False)
    tab=df.groupby(["axis","end","order","metric","model"]).error.mean().unstack()
    tab.to_csv(HERE/(pop+"_harmonic_time.csv"))
    for (a,order,metric),g in df.query("end==2").groupby(["axis","order","metric"]):
        means=g.groupby(["flight","model"]).error.mean().unstack()
        for m in means:
            if m!="tcn":paired(means[m]-means.tcn,pop,f"order_{order}_{metric}_gap",m,"C1",a)
pd.DataFrame(effects,columns=["population","contrast","model","arm","axis","flights","estimate","lower","upper"]).to_csv(HERE/"harmonic_effects.csv",index=False)
