"""Paired flight bootstrap on seed-averaged RMSE. The sampling unit is a whole flight."""
import itertools
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import OUT,AXES,MODELS,SEEDS,HORIZONS,TASKS

LABELS=AXES+["velocity","rate","relative_score","raw_scale_score"]
PATHS=["RAW","AVG","RAW_to_AVG"]
def features(rms,base,raw_base):
    return np.concatenate((rms,np.linalg.norm(rms[...,:3],axis=-1,keepdims=True),
        np.linalg.norm(rms[...,3:],axis=-1,keepdims=True),(rms/base).mean(-1,keepdims=True),
        (rms/raw_base).mean(-1,keepdims=True)),axis=-1)

def main():
    metrics=pd.read_parquet(OUT/"flight_mse.parquet")
    flights=sorted(metrics.flight.unique());n=len(flights)
    draws=np.random.default_rng(17).multinomial(n,np.full(n,1/n),size=2000)
    weights=np.vstack([np.ones(n),draws])/n
    summary=[];individual=[];contrasts=[]
    for (h,scope),g in metrics.groupby(["horizon","scope"]):
        def get(model,seed,path):
            d=g[(g.model==model)&(g.seed==seed)&(g.path==path)].set_index("flight")
            assert d.index.is_unique and set(d.index)==set(flights)
            return np.sqrt(weights@d.loc[flights,AXES].to_numpy())
        base={p:get("persistence",0,p) for p in PATHS}
        matrix={}
        for p in PATHS:
            target="RAW" if p=="RAW" else "AVG"
            for model in ["persistence",*MODELS]:
                rows=[]
                for seed in ([0] if model=="persistence" else SEEDS):
                    rms=base[p] if seed==0 else get(model,seed,p)
                    a=features(rms,base[target],base["RAW"]);rows.append(a)
                    individual.extend(dict(horizon=h,scope=scope,path=p,model=model,seed=seed,metric=k,value=v) for k,v in zip(LABELS,a[0]))
                arr=np.stack(rows);avg=arr.mean(0);matrix[p,model]=avg
                for j,metric in enumerate(LABELS):
                    lo,hi=np.quantile(avg[1:,j],[.025,.975])
                    summary.append(dict(horizon=h,scope=scope,path=p,model=model,metric=metric,value=avg[0,j],flight_lo=lo,flight_hi=hi,seed_sd=arr[:,0,j].std(ddof=1) if len(rows)>1 else 0.,seed_min=arr[:,0,j].min(),seed_max=arr[:,0,j].max()))
        def append(kind,first,second,path,delta):
            low,high=np.quantile(delta[1:],[.025,.975],axis=0)
            contrasts.extend(dict(kind=kind,first=first,second=second,path=path,horizon=h,scope=scope,metric=k,delta=v,lo=l,hi=u,flights=n) for k,v,l,u in zip(LABELS,delta[0],low,high))
        for model in MODELS:
            append("direct_slow_gain",model,model,"RAW_to_AVG minus AVG",matrix["RAW_to_AVG",model]-matrix["AVG",model])
            for p in PATHS:
                target="RAW" if p=="RAW" else "AVG"
                append("gain_vs_persistence","persistence",model,p,matrix[target,"persistence"]-matrix[p,model])
        for a,b in itertools.combinations(MODELS,2):
            for p in PATHS:
                append("architecture_gap",a,b,p,matrix[p,a]-matrix[p,b])
            append("task_interaction",a,b,"(a-b) RAW minus (a-b) AVG",(matrix["RAW",a]-matrix["RAW",b])-(matrix["AVG",a]-matrix["AVG",b]))
    s=pd.DataFrame(summary);s.to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame(individual).to_csv(OUT/"per_seed.csv",index=False)
    d=pd.DataFrame(contrasts);d.to_csv(OUT/"paired_bootstrap.csv",index=False)
    fb=pd.read_parquet(OUT/"flight_bands.parquet")
    byseed=fb.groupby(["model","seed","horizon","axis","band"]).agg(mse=("mse","mean"),flights=("flight","nunique"),flight_windows=("windows","sum")).reset_index()
    byseed["rmse"]=np.sqrt(byseed.mse)
    byseed.to_csv(OUT/"harmonics_per_seed.csv",index=False)
    fig,ax=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    palette=dict(zip(["persistence",*MODELS],["#777777","#D55E00","#0072B2","#009E73","#CC79A7","#AF8618"]))
    for j,path in enumerate(PATHS):
        for i,metric in enumerate(["velocity","rate"]):
            a=ax[i,j]
            for model in palette:
                v=s[(s.path==path)&(s.model==model)&(s.metric==metric)&(s.scope=="full")].sort_values("horizon")
                a.plot(v.horizon,v.value,marker=".",label=model,color=palette[model],ls="--" if model=="persistence" else "-")
            a.set_title(path.replace("_to_"," → "));a.set_xticks(HORIZONS);a.set_xlabel("horizon (s)")
            a.set_ylabel("vector RMSE ("+("m/s)" if i==0 else "rad/s)"))
    ax[0,0].legend(ncol=2,fontsize=8);fig.savefig(OUT/"horizon_vectors.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,7),layout="constrained")
    for j,(axis,a) in enumerate(zip(AXES,axes.flat)):
        for m in MODELS:
            x=s[(s.model==m)&(s.metric==axis)&(s.scope=="full")&(s.path=="RAW_to_AVG")]
            y=s[(s.model==m)&(s.metric==axis)&(s.scope=="full")&(s.path=="AVG")]
            a.plot(x.horizon,x.value.to_numpy()-y.value.to_numpy(),label=m,color=palette[m],marker=".")
        a.axhline(0,color="black",lw=.6);a.set_title(axis);a.set_xlabel("horizon (s)")
        a.set_ylabel("RAW → AVG minus direct ("+("m/s)" if j<3 else "rad/s)"));a.set_xticks(HORIZONS)
    axes[0,0].legend(fontsize=8);fig.savefig(OUT/"slow_contrast_axes.png",dpi=160);plt.close(fig)
    # Six axis curves including both endpoint and cumulative trajectory scores.
    for path in PATHS:
        fig,axes=plt.subplots(2,6,figsize=(18,6),layout="constrained")
        for i,scope in enumerate(("full","endpoint")):
            for j,axis in enumerate(AXES):
                a=axes[i,j]
                for m in palette:
                    g=s[(s.path==path)&(s.model==m)&(s.scope==scope)&(s.metric==axis)]
                    a.plot(g.horizon,g.value,color=palette[m],label=m,marker=".",ls="--" if m=="persistence" else "-")
                a.set_title(axis+" · "+scope);a.set_ylabel("m/s" if j<3 else "rad/s");a.set_xticks(HORIZONS);a.set_xlabel("horizon (s)")
        axes[0,0].legend(fontsize=7);fig.savefig(OUT/("axes_"+path+".png"),dpi=140);plt.close(fig)

if __name__=="__main__":main()
