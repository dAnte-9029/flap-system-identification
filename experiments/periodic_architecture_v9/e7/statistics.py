"""Equal-flight summaries and bootstrap on identical paired support."""
from analyze import *
import matplotlib.pyplot as plt

POPS=("development","historical_holdout")
FEATURES=["strength","harmonic_rms","within_rms","stability","frequency_hz","period_cv","slow_range","control_range","motion_rms"]


def cluster_ci(x):
    y=np.asarray(x)
    assert y.ndim==2 and len(y)>1 and np.isfinite(y).all()
    draws=np.random.default_rng(17).multinomial(len(y),np.full(len(y),1/len(y)),size=2000)/len(y)
    lo,hi=np.quantile(draws@y,[.025,.975],axis=0)
    return np.stack((y.mean(0),lo,hi),axis=1)


def summarize_coeffs(pop):
    directory=OUT/pop
    model_ids=members().query("arm=='C1' and train_steps==100").id.tolist()
    assert len(model_ids)==15
    frames=[];metadata=[]
    for path in sorted(directory.glob("coeff_*.parquet")):
        df=pd.read_parquet(path)
        if df.empty:continue
        flight=df.window.iat[0].rsplit(":",3)[0]
        for ch,g in df.groupby("channel"):
            j="vw".index(ch)
            # Aggregate separately by order, reference fit, window and flight.
            for settings in ("B","C"):
                orders=3 if settings=="B" else g.order.max()
                for order in range(1,orders+1):
                    block=g if settings=="B" else g[g.order>=order]
                    if block.empty:continue
                    sl=slice((order-1)*96,order*96)
                    cs=np.stack([v[sl] for v in block[settings+"_coeff"]]).reshape(-1,2,16,3).astype(float)
                    amp=np.linalg.norm(cs,axis=1)
                    phi=np.arctan2(cs[:,1],cs[:,0])
                    amp_err=np.abs(amp[:,1:]-amp[:,:1])
                    phase_err=np.abs(np.angle(np.exp(1j*(phi[:,1:]-phi[:,:1]))))*180/np.pi
                    # Euclidean error of the predicted adjacent complex coefficient difference.
                    adj=(np.diff(block.cycle)==1)&(block.window.to_numpy()[1:]==block.window.to_numpy()[:-1])
                    diff=np.diff(cs[:,:,1:]-cs[:,:,:1],axis=0)
                    delta=np.linalg.norm(diff,axis=1)
                    for metric,values,ids in (("amplitude_mae",amp_err,block.window),("phase_mae_deg",phase_err,block.window),("adjacent_coefficient_change_mae",delta[adj],block.window.iloc[1:][adj])):
                        if not len(values):continue
                        mean=pd.DataFrame(values.reshape(len(values),-1)).groupby(np.asarray(ids)).mean().mean().to_numpy().reshape(15,3)
                        for m,a in np.ndindex(mean.shape):
                            frames.append((flight,AXES[3*j+a],settings,order,model_ids[m],metric,len(ids),len(set(ids)),mean[m,a]))
        metadata.append((path.name,df.window.iat[0],len(df)))
    pd.DataFrame(frames,columns=["flight","axis","fit","order","member","metric","beats_or_pairs","windows","mean"]).to_parquet(directory/"coefficient_flight.parquet",index=False)
    pd.DataFrame(metadata,columns=["file","first_window","records"]).to_csv(directory/"coefficient_index.csv",index=False)


def decomposition_summary(pop):
    directory=OUT/pop
    screen=pd.read_parquet(directory/"screen.parquet")
    support=[]
    effects=[];all_flights=[]
    for variant in ("primary","low2","high_support"):
        data=pd.read_parquet(directory/f"windows_{variant}.parquet")
        flights=data.groupby(["axis","model","seed","flight"])[METRICS].mean().reset_index()
        flights["variant"]=variant;all_flights.append(flights)
        for ch,j in (("v",0),("w",1)):
            g=screen[(screen.channel==ch)&(screen.max_order>=(4 if variant=="high_support" else 3))]
            admitted=data[data.axis==AXES[3*j]].window.unique()
            g=g[g.window.isin(admitted)]
            support.append((pop,variant,ch,g.flight.nunique(),g.window.nunique(),len(g),len(g.drop_duplicates(["flight","trace","cycle"])),g.samples.sum(),g.max_order.min(),g.max_order.max()))
        for (axis,model),other in flights[flights.model!="tcn"].groupby(["axis","model"]):
            cols=["flight","seed"]
            common=flights[(flights.model=="tcn")&(flights.axis==axis)].set_index(cols)[METRICS]
            dif=(other.set_index(cols)[METRICS]-common).groupby("flight").mean()
            dif["fixed_residual"]=dif.between+dif.higher+dif.remainder
            dif["between_minus_half_total"]=dif.between-.5*dif.total
            dif["between_minus_half_fixed_residual"]=dif.between-.5*dif.fixed_residual
            for name,(val,lo,hi) in zip(dif,cluster_ci(dif)):
                effects.append((pop,variant,axis,model,name,len(dif),val,lo,hi))
    pd.concat(all_flights).to_parquet(directory/"flight_seed_components.parquet",index=False)
    sout=pd.DataFrame(support,columns=["population","variant","channel","flights","windows","beat_occurrences","distinct_trace_cycles","native_points","min_order","max_order"])
    sout.to_csv(directory/"support.csv",index=False)
    eff=pd.DataFrame(effects,columns=["population","variant","axis","model","term","flights","estimate","lo","hi"])
    eff.to_csv(directory/"effects.csv",index=False)
    en=pd.read_parquet(directory/"truth.parquet").groupby(["variant","axis","flight"])[NAMES].mean().reset_index()
    en.to_parquet(directory/"truth_flight.parquet",index=False)
    cross=pd.read_parquet(directory/"crossfit.parquet")
    groups=cross.groupby(["axis","flight"]).mean(numeric_only=True)
    groups.to_csv(directory/"crossfit_flight.csv")
    cs=[]
    for axis,g in groups.groupby("axis"):
        vals=cluster_ci(g)
        for key,num in zip(g.columns,vals):cs.append((axis,key,cross[cross.axis==axis].window.nunique(),len(g),*num))
    pd.DataFrame(cs,columns=["axis","member","windows","flights","estimate","lo","hi"]).to_csv(directory/"crossfit_summary.csv",index=False)
    fig,axs=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for a,ax in zip(AXES,axs.flat):
        df=eff[(eff.variant=="primary")&(eff.axis==a)]
        for m,(model,g) in enumerate(df.groupby("model")):
            v=g.set_index("term").loc[NAMES]
            x=np.arange(5)+(m-1.5)*.13
            ax.errorbar(x,v.estimate,yerr=[v.estimate-v.lo,v.hi-v.estimate],fmt=".",label=model)
        ax.axhline(0,color="grey",lw=.7); ax.set(title=a,ylabel="Reference minus TCN MSE",xticks=range(5),xticklabels=NAMES)
        ax.tick_params(axis="x",labelrotation=20)
    axs.flat[0].legend()
    fig.savefig(directory/"component_advantages.pdf");plt.close(fig)
    tab=eff.query("variant=='primary' and axis=='q' and model=='transformer'")[["term","estimate","lo","hi"]]
    tab.to_latex(directory/"q_components.tex",index=False,escape=True,float_format="%.5f")


def associations(pop):
    directory=OUT/pop
    data=pd.read_parquet(directory/"windows_primary.parquet")
    gr=data.groupby(["flight","window","axis","model"])[METRICS].mean()
    cols=["total",*NAMES,"cross_sum"]
    feat_file=OUT.parent/"e6"/f"{pop}_windows.parquet"
    features=pd.read_parquet(feat_file).set_index(["flight","window","axis"])
    sd=pd.read_csv(OUT.parent/"e6/development_scales.csv").query("reference=='transformer'").set_index(["axis","variable"])
    results=[]
    for model in ("mlp","gru","lstm","transformer"):
        gaps=gr.xs(model,level="model")-gr.xs("tcn",level="model")
        gaps["cross_sum"]=gaps[[c for c in gaps if "_x_" in c]].sum(axis=1)
        frame=gaps[cols].join(features[FEATURES],validate="one_to_one")
        assert frame.notna().all().all()
        for axis,g in frame.groupby(level="axis"):
            for spec,xnames in [("marginal",FEATURES),("adjusted",[n for n in FEATURES if n!="within_rms"])]:
                gram=[];rhs=[]
                for _,by in g.groupby(level="flight"):
                    x=by[xnames].to_numpy()/sd.loc[axis].loc[xnames].dev_sd.to_numpy()
                    y=by[cols].to_numpy()
                    x=x-x.mean(0);y=y-y.mean(0)
                    gram.append(x.T@x/len(x));rhs.append(x.T@y/len(y))
                gram=np.stack(gram);rhs=np.stack(rhs)
                n=len(gram);rng=np.random.default_rng(17)
                weights=np.vstack([np.ones(n)/n,rng.multinomial(n,np.ones(n)/n,size=2000)/n])
                def avg(x):return (weights@x.reshape(n,-1)).reshape((len(weights),)+x.shape[1:])
                xx,xy=avg(gram),avg(rhs)
                beta=xy/xx.diagonal(axis1=1,axis2=2)[:,:,None] if spec=="marginal" else np.linalg.solve(xx,xy)
                np.testing.assert_allclose(beta[:,:,0],beta[:,:,1:].sum(2),atol=1e-8)
                limits=np.quantile(beta[1:],[.025,.975],axis=0)
                for k,f in enumerate(xnames):
                    for m,c in enumerate(cols):
                        results.append((axis,model,spec,f,c,n,beta[0,k,m],limits[0,k,m],limits[1,k,m]))
    pd.DataFrame(results,columns=["axis","model","spec","feature","component","flights","estimate","lo","hi"]).to_csv(directory/"component_associations.csv",index=False)


if __name__=="__main__":
    for pop in sys.argv[1:] or POPS:
        decomposition_summary(pop);summarize_coeffs(pop);associations(pop)
        print(pop,"flight/seed/axis component, coefficients and slope summaries verified",flush=True)
