"""Fixed-seed, whole-flight paired RMSE bootstrap. Every contrast shares flight draws."""
import sys
import itertools
import numpy as np
import pandas as pd
from protocol import *
LABELS=AXES+["velocity","rate","relative_score"]

def rms_on_draws(g,flights,weights):
    a=g.set_index("flight").reindex(flights)[AXES].to_numpy()
    finite=np.isfinite(a)
    denom=weights@finite.astype(float)
    val=np.divide(weights@np.nan_to_num(a),denom,out=np.full_like(denom,np.nan),where=denom>0)
    return np.sqrt(val)

def metrics(rms,base):
    return np.concatenate([rms,np.linalg.norm(rms[:,:3],axis=1,keepdims=True),np.linalg.norm(rms[:,3:],axis=1,keepdims=True),(rms/base).mean(axis=1,keepdims=True)],axis=1)

def summary(stage):
    out=OUT/stage;df=pd.read_parquet(out/"flight_mse.parquet")
    flights=sorted(df.flight.unique());n=len(flights)
    draws=np.random.default_rng(17).multinomial(n,np.full(n,1/n),size=2000)
    weights=np.vstack([np.ones(n),draws])/n
    summaries=[];contrasts=[];seeds=[];seed_diffs=[];cache={}
    for (var,scope,start,h),g in df.groupby(["variant","scope","start","horizon"]):
        keys=dict(variant=var,scope=scope,start=start,horizon=h)
        def save_stats(dst,arr,fields):
            a=arr.mean(axis=0)
            bounds=np.nanquantile(a[1:],[.025,.975],axis=0)
            for k,label in enumerate(LABELS):
                if not np.isfinite(a[0,k]):continue
                dst.append({**keys,**fields,"metric":label,"value":a[0,k],"lo":bounds[0,k],"hi":bounds[1,k],
                            "seed_min":arr[:,0,k].min(),"seed_max":arr[:,0,k].max()})
        lookup={}
        for hold in ("slow_hold","raw_hold"):
            rows=g[g.path==hold]
            if len(rows):lookup[hold]=rms_on_draws(rows,flights,weights)
        table={}
        for (model,path),rows in g.groupby(["model","path"]):
            base=lookup["raw_hold" if path in ("RAW","raw_hold") else "slow_hold"]
            arr=np.stack([metrics(rms_on_draws(part,flights,weights),base) for _,part in rows.groupby("seed")])
            assert arr.shape[0]==(1 if model=="persistence" else 3)
            table[model,path]=arr
            save_stats(summaries,arr,dict(model=model,path=path))
            for seed,x in zip([0] if model=="persistence" else SEEDS,arr[:,0]):
                seeds.extend({**keys,"model":model,"path":path,"seed":seed,"metric":k,"value":v} for k,v in zip(LABELS,x))
        def contrast(kind,first,second,path,arr):
            fields=dict(kind=kind,first=first,second=second,path=path)
            save_stats(contrasts,arr,fields)
            for seed,x in zip(SEEDS,arr[:,0]):
                seed_diffs.extend({**keys,**fields,"seed":seed,"metric":k,"value":v} for k,v in zip(LABELS,x))
        for (m,path),arr in table.items():
            if m=="persistence":continue
            base="raw_hold" if path=="RAW" else "slow_hold"
            contrast("gain_vs_hold","persistence",m,path,table["persistence",base]-arr)
        for m in MODELS:
            if (m,"RAW_to_AVG") in table:
                diff=table[m,"RAW_to_AVG"]-table[m,"AVG"]
                contrast("direct_AVG_gain",m,m,"RAW_to_AVG minus AVG",diff)
                if var=="moving":cache[(m,scope,start,h)]=diff
            else:contrast("RAW_history_gain",m,m,"B2 minus B1",table[m,"B2"]-table[m,"B1"])
        if var=="moving":
            for m,l in itertools.combinations(MODELS,2):
                for path in (["B1","B2"] if stage=="B" else ["RAW","AVG","RAW_to_AVG"]):
                    contrast("architecture_gap",m,l,path,table[m,path]-table[l,path])
                if stage!="B":
                    interaction=(table[m,"RAW"]-table[l,"RAW"])-(table[m,"AVG"]-table[l,"AVG"])
                    contrast("task_interaction",m,l,"RAW gap minus AVG gap",interaction)
    for fname,rows in [("metrics",summaries),("paired",contrasts),("seeds",seeds),("paired_seeds",seed_diffs)]:
        pd.DataFrame(rows).to_parquet(out/(fname+".parquet"),index=False)
    focus=pd.DataFrame(contrasts)
    focus=focus[(focus["kind"].isin(["direct_AVG_gain","RAW_history_gain"]))&(focus["scope"]=="full")&(focus["variant"]=="moving")&(((focus.horizon==.5)&(focus.metric=="rate"))|((focus.horizon==2)&focus.metric.isin(["vD","relative_score"])))]
    focus.to_csv(out/"primary.csv",index=False)
    dump(OUT/(stage+"_findings.json"),dict(stage=stage,primary=focus[["first","metric","horizon","value","lo","hi","seed_min","seed_max"]].to_dict("records")))
    return cache

def change():
    i=summary("I");a=summary("A");records=[]
    for key,after in a.items():
        delta=(after-i[key]).mean(0)
        lo,hi=np.quantile(delta[1:],[.025,.975],axis=0)
        m,scope,start,h=key
        records.extend(dict(model=m,scope=scope,start=start,horizon=h,metric=k,change=v,lo=l,hi=u) for k,v,l,u in zip(LABELS,delta[0],lo,hi))
    pd.DataFrame(records).to_csv(OUT/"change_in_direct_AVG_gain.csv",index=False)
if __name__=="__main__":
    if sys.argv[1]=="change":change()
    else:summary(sys.argv[1])
