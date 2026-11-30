"""Compare RAW and AVG rankings at identical motion-feature thresholds."""
from decomposition import *
from evidence import paired,effects
for pop in ("development","historical_holdout"):
    f=pd.read_parquet(HERE/(pop+"_windows.parquet")).set_index(["window","axis"])
    cut=pd.read_csv(HERE/"conditional.csv").query("population==@pop").drop_duplicates(["axis","feature"]).set_index(["axis","feature"])
    native,_,_=population(pop)
    ids=pd.read_parquet(native/"windows.parquet")
    groups={arm:members().query("arm==@arm and train_steps==100").sort_values(["model","seed"]) for arm in ("C1","C2","C3")}
    arrays={arm:[np.load(predictions(pop,r.extra)/(r.id+".npy"),mmap_mode="r") for r in group.itertuples()] for arm,group in groups.items()}
    estimates=[]
    for trace,group in ids.groupby("trace"):
        with np.load(native/(trace+".npz")) as z:d=dict(z)
        for row in group.itertuples():
            dec=row.decision_us*1e-6
            for j,ch in enumerate("vw"):
                t=d["t"+ch]
                lo,hi=t.searchsorted([dec,dec+2],"right")
                pos=((t[lo:hi]-dec)*50).clip(0,100)
                ix=pos.astype(int).clip(0,99)
                alpha=(pos-ix)[:,None,None]
                for arm,paths in arrays.items():
                    nodes=np.stack([p[row.Index,:,3*j:3*j+3] for p in paths],axis=1)
                    pred=nodes[ix]+alpha*(nodes[ix+1]-nodes[ix])
                    if arm=="C1":
                        pred,target=filtered_prediction(t,d["raw"+ch],d["left"+ch][lo:hi],lo,hi,pred,dec,d["pub"+ch],np.ones(len(pos),bool))
                    else:target=d["avg"+ch][lo:hi]
                    mse=((pred-target[:,None])**2).mean(0)
                    estimates.extend((row.window,AXES[3*j+a],arm,mse[:,a]) for a in range(3))
    ranks=[]
    for arm,g in groups.items():
        model_order=g.model.unique()
        part=[x for x in estimates if x[2]==arm]
        keys=pd.MultiIndex.from_tuples([x[:2] for x in part],names=["window","axis"])
        df=f.loc[keys].copy()
        vals=np.stack([x[3] for x in part]).reshape(-1,5,3).mean(2)
        for i,m in enumerate(model_order):df[m]=vals[:,i]
        for axis,gaxis in df.reset_index().groupby("axis"):
            for feature in ("strength","stability","control_range","slow_range","period_cv"):
                cuts=cut.loc[axis,feature]
                levels=np.searchsorted([cuts.cut1,cuts.cut2],gaxis[feature])
                for level,name in ((0,"low"),(2,"high")):
                    use=gaxis[levels==level]
                    means=use.groupby("flight")[list(model_order)].mean()
                    for m,v in means.mean().items():
                        ranks.append((pop,arm,axis,feature,name,m,v))
                        if m=="tcn":continue
                        def raw(model):
                            names=[f"{model}_C1_{seed}_n100" for seed in (17,29,43)]
                            return use[names].mean(axis=1).groupby(use.flight).mean()
                        paired((raw(m)-raw("tcn"))-(means[m]-means.tcn),pop,f"{feature}_{name}_raw_minus_avg_gap",m,arm,axis)
    pd.DataFrame(ranks,columns=["population","arm","axis","feature","level","model","avg_mse"]).to_csv(HERE/(pop+"_conditional_avg.csv"),index=False)
pd.DataFrame(effects,columns=["population","contrast","model","arm","axis","flights","estimate","lower","upper"]).to_csv(HERE/"target_condition_effects.csv",index=False)
