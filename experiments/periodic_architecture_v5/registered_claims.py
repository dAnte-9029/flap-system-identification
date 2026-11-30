"""Publish the prespecified directional claims, all architecture pairs and descriptive ranks."""
import argparse
import numpy as np
import pandas as pd
from frozen import *


def claims():
    entries=[]
    def add(id,rq,family,model,kind,name,n,ref,horizon,metric,sign):
        entries.append(dict(claim=id,rq=rq,family=family,model=model,kind=kind,name=name,train_steps=n,reference_steps=ref,
                            scope="full",variant="moving",horizon=horizon,metric=metric,expected_sign=sign))
    for m in MODELS:
        add("A_short_rate_"+m,"RQ1","C",m,"gain","direct_AVG_gain",25,0,.5,"rate",1)
    for m,sign in (("gru",1),("tcn",-1)):
        add("B_short_history_"+m,"RQ2","C",m,"gain","RAW_history_gain",25,0,2,"vD",sign)
        add("B_change_"+m,"RQ2","C",m,"horizon_interaction","RAW_history_gain",100,25,2,"vD",-sign)
    add("B_architecture_by_horizon","RQ2","C","TCN_minus_GRU","three_way_interaction","RAW_history_gain",100,25,2,"vD",1)
    for m in ("gru","tcn"):
        add("C_contraction_"+m,"RQ3","D",m,"horizon_interaction","residual_gain",100,25,2,"vD",-1)
    for metric in ("vD","velocity","rate","relative_score"):
        add("C_long_residual_tcn_"+metric,"RQ3","D","tcn","gain","residual_gain",100,0,2,metric,1)
    return pd.DataFrame(entries)


def write(part,allow_test=False):
    partition_gate(part,allow_test)
    dest=OUT/part
    if not json.loads((dest/"score_status.json").read_text())["evaluable"]:return
    criteria=claims()
    key=list(criteria.columns.difference(["claim","rq","expected_sign"]))
    summary=pd.read_csv(dest/"primary.csv").drop(columns="rq")
    merged=criteria.merge(summary,on=key,validate="one_to_many")
    assert set(merged.claim)==set(criteria.claim)
    coverage=pd.read_csv(dest/"admission_by_flight.csv").query("admitted>0")
    counts=coverage.groupby("date").size().to_dict();counts["all"]=len(coverage)
    merged["n_flights"]=merged.stratum.map(counts)
    lower=np.minimum(merged.expected_sign*merged.lo,merged.expected_sign*merged.hi)
    upper=np.maximum(merged.expected_sign*merged.lo,merged.expected_sign*merged.hi)
    signed=merged[["seed_17","seed_29","seed_43"]].multiply(merged.expected_sign,axis=0)
    merged["assessment"]=np.select([merged.n_flights<2,(lower>0)&signed.gt(0).all(axis=1),
        (upper<0)&signed.lt(0).all(axis=1)],["insufficient_flights","supported_direction","opposite_direction"],default="inconclusive")
    if part=="test":
        dev=pd.read_csv(OUT/"validation/claims.csv").query("stratum=='all'")
        merged=merged.merge(dev[["claim","value","lo","hi","assessment"]],on="claim",validate="many_to_one",
                            suffixes=("","_development"))
    merged.to_csv(dest/"claims.csv",index=False)
    pairs=[];ranks=[]
    for group in counts:
        c=pd.read_parquet(dest/"C"/f"statistics_{group}.parquet")
        z=c.query("variant=='moving' and scope=='full' and horizon==0.5 and train_steps==25 and metric=='relative_score'")
        pairs.append(z[z.kind.isin(["architecture_gap","task_architecture_interaction"])])
        a=z[z.kind.eq("rmse")].copy()
        for col in ("value","seed_17","seed_29","seed_43"):
            a["rank_"+col]=a.groupby("name")[col].rank(method="min")
        ranks.append(a)
    pd.concat(pairs).to_csv(dest/"rq1_architecture_pairs.csv",index=False)
    pd.concat(ranks).to_csv(dest/"rq1_descriptive_ranks.csv",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("part",choices=["validation","test"]);p.add_argument("--authorized-test",action="store_true")
    a=p.parse_args();write(a.part,a.authorized_test)
