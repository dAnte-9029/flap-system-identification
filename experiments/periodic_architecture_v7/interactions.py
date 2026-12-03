"""Paired whole-flight contrasts on native-window MSE. Bootstrap seeds are fixed."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
AXES=["vN","vE","vD","p","q","r"]
METRICS=AXES+["velocity","rate","relative_score"]
MODELS=["mlp","gru","lstm","tcn","transformer"]
PATHS=["C1_raw","C1_avg","C2","C3"]
SEEDS=[17,29,43]

def summarize(pop,stratum,frame):
    rows=[]
    flights=sorted(frame.flight.unique())
    n=len(flights)
    draws=np.random.default_rng(17).multinomial(n,np.full(n,1/n),2000)
    weights=np.vstack((np.ones(n),draws))/n
    for (scope,start,end),g in frame.groupby(["scope","start","horizon"]):
        def roots(x):
            mse=x.set_index("flight").loc[flights,AXES].to_numpy()
            assert np.isfinite(mse).all()
            return np.sqrt(weights @ mse)
        holds={key:roots(g[g.path==key]) for key in ["raw_hold","slow_hold"]}
        def metrics(x,b):
            return np.column_stack((x,np.linalg.norm(x[:,:3],axis=1),np.linalg.norm(x[:,3:],axis=1),(x/b).mean(axis=1)))
        def record(kind,model,path,steps,a,b=None,against="",ref_steps=0,lineage="original"):
            # All effects are paired, including the percentage relative to the reference.
            pooled=a.mean(axis=0)
            interval=np.quantile(pooled[1:],[.025,.975],axis=0)
            pct=100*pooled/b.mean(axis=0) if b is not None else None
            pct_ci=np.quantile(pct[1:],[.025,.975],axis=0) if pct is not None else None
            for j,metric in enumerate(METRICS):
                rows.append(dict(population=pop,stratum=stratum,scope=scope,start=start,horizon=end,
                    kind=kind,model=model,path=path,steps=steps,reference=against,reference_steps=ref_steps,
                    lineage=lineage,metric=metric,value=pooled[0,j],lo=interval[0,j],hi=interval[1,j],
                    seed17=a[0,0,j],seed29=a[1,0,j],seed43=a[2,0,j],
                    pct=pct[0,j] if pct is not None else np.nan,
                    pct_lo=pct_ci[0,j] if pct is not None else np.nan,pct_hi=pct_ci[1,j] if pct is not None else np.nan))
        for name,base in holds.items():
            b=metrics(base,base)
            record("rmse","persistence",name,0,np.broadcast_to(b,(3,*b.shape)))
        scores={}
        gains={}
        changes={}
        def tag(m,k):
            return "supplement" if k==100 and m in ("mlp","lstm","transformer") else "original"
        for (m,k,p),group in g[g.model!="persistence"].groupby(["model","train_steps","path"]):
            b=holds["raw_hold" if p=="C1_raw" else "slow_hold"]
            a=np.stack([metrics(roots(group[group.seed==s]),b) for s in SEEDS])
            scores[m,k,p]=a
            record("rmse",m,p,k,a,lineage=tag(m,k))
            if scope!="growth":
                hold=np.broadcast_to(metrics(b,b),a.shape)
                record("gain_vs_hold",m,p,k,hold-a,hold,"persistence",lineage=tag(m,k))
        for m,k,p in scores:
            if p!="C3": continue
            b=scores[m,k,p]
            for name,reference,treatment in [("history","C3","C2"),("direct_avg","C1_avg","C3")]:
                base=scores[m,k,reference]
                gain=base-scores[m,k,treatment]
                record(name,m,treatment,k,gain,base,reference,lineage=tag(m,k))
                if name=="history": gains[m,k]=gain
        if scope=="growth": continue
        for m in MODELS:
            for p in PATHS:
                old=scores[m,25,p]
                record("long_supervision",m,p,100,old-scores[m,100,p],old,p,25,tag(m,100))
            changes[m]=gains[m,100]-gains[m,25]
            record("history_horizon",m,"C2",100,changes[m],against="C3",ref_steps=25,lineage=tag(m,100))
        for m,other in combinations(MODELS,2):
            lineage="supplement" if "supplement" in (tag(m,100),tag(other,100)) else "original"
            record("history_horizon_pair",m,"C2",100,changes[m]-changes[other],against=other,ref_steps=25,lineage=lineage)
            for k in (25,100):
                label=lineage if k==100 else "original"
                record("history_arch_pair",m,"C2",k,gains[m,k]-gains[other,k],against=other,lineage=label)
                for p in PATHS:
                    b=scores[other,k,p]
                    record("architecture_gain",m,p,k,b-scores[m,k,p],b,other,lineage=label)
    return pd.DataFrame(rows)

def main(pop):
    directory=OUT/pop
    old=pd.read_parquet(directory/"original/flight_mse.parquet").query("variant=='moving'")
    new=pd.read_parquet(directory/"supplement/flight_mse.parquet").query("variant=='moving'")
    cols=["flight","scope","start","horizon","path"]
    def baseline(x): return x[x.model=="persistence"].set_index(cols)[AXES].sort_index()
    np.testing.assert_allclose(baseline(old),baseline(new),atol=1e-10,rtol=1e-8)
    combined=pd.concat([old,new[new.model!="persistence"]],ignore_index=True)
    assert not combined.duplicated(cols+["model","train_steps","seed"]).any()
    v6=HERE.parents[2]/"periodic-dynamics-architecture-comparison-v6/experiments/periodic_architecture_v6/results"
    coverage=pd.read_csv(v6/("development_replay" if pop=="development" else pop)/"admission_by_flight.csv")
    groups=[("all",combined)]+[(day,combined[combined.flight.isin(ids.flight)]) for day,ids in coverage.groupby("date") if ids.admitted.sum()]
    for day,group in groups:
        summarize(pop,day,group).to_parquet(directory/f"statistics_{day}.parquet",index=False)

if __name__=="__main__":
    import sys
    main(sys.argv[1])
