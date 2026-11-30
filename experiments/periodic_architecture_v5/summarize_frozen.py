"""Common flight draws for every member, architecture, horizon and paired contrast."""
import argparse
from itertools import combinations
import numpy as np
import pandas as pd
from frozen import *
sys.path.insert(0,str(V2))
from summarize import LABELS, metrics, rms_on_draws


def compute(frame,family,stratum,flights):
    rows=[]
    count=len(flights)
    draws=np.random.default_rng(17).multinomial(count,np.full(count,1/count),size=2000)
    weights=np.vstack((np.ones(count),draws))/count
    for (variant,scope,start,horizon),group in frame[frame.flight.isin(flights)].groupby(["variant","scope","start","horizon"]):
        coord=dict(stratum=stratum,family=family,variant=variant,scope=scope,start=start,horizon=horizon)
        def record(kind,model,name,n,ref,arr):
            val=arr.mean(axis=0)
            bounds=np.nanquantile(val[1:],(.025,.975),axis=0)
            for i,label in enumerate(LABELS):
                if not np.isfinite(val[0,i]):continue
                seeds=dict(zip(["seed_17","seed_29","seed_43"],arr[:,0,i])) if len(arr)==3 else {}
                rows.append(dict(**coord,kind=kind,model=model,name=name,train_steps=n,reference_steps=ref,
                                 metric=label,value=val[0,i],lo=bounds[0,i],hi=bounds[1,i],**seeds))
        base={};table={};gains={}
        for hold in ("slow_hold","raw_hold"):
            g=group[group.path==hold]
            if len(g):
                base[hold]=rms_on_draws(g,flights,weights)
                record("rmse","persistence",hold,0,0,metrics(base[hold],base[hold])[None])
        for (m,n,p),g in group[group.model!="persistence"].groupby(["model","train_steps","path"]):
            assert sorted(g.seed.unique())==SEEDS
            b=base["raw_hold" if p=="C1_raw" else "slow_hold"]
            arr=np.stack([metrics(rms_on_draws(z,flights,weights),b) for _,z in g.groupby("seed")])
            table[m,n,p]=arr
            record("rmse",m,p,n,0,arr)
            record("gain_vs_hold",m,p,n,0,metrics(b,b)[None]-arr)
        formulas={"direct_AVG_gain":("C1_avg","C3"),"RAW_history_gain":("C3","C2"),"C1_over_C2":("C2","C1_avg")} if family=="C" else {"residual_gain":("D1","D2")}
        for name,(baseline,treatment) in formulas.items():
            for m,n,p in table:
                if p!=baseline:continue
                gain=table[m,n,baseline]-table[m,n,treatment]
                gains[m,n,name]=gain
                record("gain",m,name,n,0,gain)
            for n in sorted(group.train_steps.unique()):
                if ("tcn",n,name) not in gains:continue
                record("architecture_interaction","TCN_minus_GRU",name,n,0,gains["tcn",n,name]-gains["gru",n,name])
            for small,large in combinations(sorted(n for m,n,k in gains if m=="gru" and k==name),2):
                changed={}
                for m in ("gru","tcn"):
                    changed[m]=gains[m,large,name]-gains[m,small,name]
                    record("horizon_interaction",m,name,large,small,changed[m])
                record("three_way_interaction","TCN_minus_GRU",name,large,small,changed["tcn"]-changed["gru"])
        if family=="C":
            for a,b in combinations(MODELS,2):
                for p in ("C1_raw","C1_avg","C2","C3"):
                    if (a,25,p) not in table:continue
                    record("architecture_gap",a+"_minus_"+b,p,25,0,table[a,25,p]-table[b,25,p])
                if (a,25,"C1_raw") in table:
                    shift=(table[a,25,"C1_raw"]-table[b,25,"C1_raw"])-(table[a,25,"C3"]-table[b,25,"C3"])
                    record("task_architecture_interaction",a+"_minus_"+b,"RAW_gap_minus_AVG_gap",25,0,shift)
    return pd.DataFrame(rows)


def main(part,allow_test=False):
    partition_gate(part,allow_test)
    folder=OUT/part
    status=json.loads((folder/"score_status.json").read_text())
    if not status["evaluable"]:return
    cov=pd.read_csv(folder/"admission_by_flight.csv")
    groups=[("all",sorted(cov.query("admitted>0").flight))]
    groups += [(date,sorted(g.query("admitted>0").flight)) for date,g in cov.groupby("date")]
    for family in ("C","D"):
        dest=folder/family;frame=pd.read_parquet(dest/"flight_mse.parquet")
        assert set(frame.flight)==set(groups[0][1])
        for stratum,flights in groups:
            if not flights:continue
            result=compute(frame,family,stratum,flights)
            result.to_parquet(dest/f"statistics_{stratum}.parquet",index=False)
        support=pd.read_csv(dest/"support.csv").merge(cov[["flight","date"]],on="flight",validate="many_to_one")
        cols=["windows_v","windows_w","points_v","points_w"]
        support.groupby(["date","variant","scope","start","horizon"])[cols].sum().to_csv(dest/"native_support_by_date.csv")
    # Prespecified endpoints. Per-date rows with zero eligible flights remain explicit in admission_by_date.
    primary=[]
    for label,flights in groups:
        if not flights:continue
        for family in ("C","D"):
            a=pd.read_parquet(folder/family/f"statistics_{label}.parquet").query("variant=='moving' and scope=='full'")
            if family=="C":
                rq1=a.query("kind=='gain' and name=='direct_AVG_gain' and horizon==0.5 and train_steps==25 and metric=='rate'")
                primary.append(rq1.assign(rq="RQ1"))
                rq2=a.query("name=='RAW_history_gain' and model in ['gru','tcn','TCN_minus_GRU'] and horizon==2 and metric=='vD'")
                primary.append(rq2.assign(rq="RQ2"))
            else:
                rq3=a.query("name=='residual_gain' and horizon==2 and (metric=='vD' or (model=='tcn' and train_steps==100 and metric in ['velocity','rate','relative_score'] and kind=='gain'))")
                primary.append(rq3.assign(rq="RQ3"))
    primary=pd.concat(primary,ignore_index=True)
    primary.to_csv(folder/"primary.csv",index=False)
    if part=="test":
        ref=pd.read_csv(OUT/"validation/primary.csv").query("stratum=='all'")
        keys=["family","variant","scope","start","horizon","kind","model","name","train_steps","reference_steps","metric","rq"]
        combined=primary.merge(ref[keys+["value","lo","hi"]],on=keys,suffixes=("","_development"),validate="many_to_one")
        combined.to_csv(folder/"test_vs_development.csv",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("part",choices=["validation","test"]);p.add_argument("--authorized-test",action="store_true")
    a=p.parse_args();main(a.part,a.authorized_test)
