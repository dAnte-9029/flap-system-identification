"""Whole-flight paired draws shared across arms, training horizons, architectures and seeds."""
import itertools
import sys
import pandas as pd
from study import *
sys.path.insert(0,str(V2))
from summarize import rms_on_draws,metrics,LABELS

def main(stage,epoch,*,destination=None,training_steps=None):
    folder=destination or OUT/f"{stage}_{epoch}";df=pd.read_parquet(folder/"flight_mse.parquet")
    flights=sorted(df.flight.unique());nf=len(flights)
    draws=np.random.default_rng(17).multinomial(nf,np.full(nf,1/nf),size=2000)
    weights=np.vstack([np.ones(nf),draws])/nf
    rows=[];seedrows=[];c=stage in ("II","C")
    sizes=training_steps if training_steps is not None else ([25,50,100] if stage=="C" else [25])
    for (var,scope,l,h),group in df.groupby(["variant","scope","start","horizon"]):
        coords=dict(variant=var,scope=scope,start=l,horizon=h)
        def record(kind,model,name,n,ref,arr):
            values=arr.mean(0)
            bounds=np.nanquantile(values[1:],(.025,.975),axis=0)
            for j,k in enumerate(LABELS):
                if not np.isfinite(values[0,j]):continue
                entry={**coords,"kind":kind,"model":model,"name":name,"train_steps":n,"reference_steps":ref,"metric":k}
                rows.append({**entry,"value":values[0,j],"lo":bounds[0,j],"hi":bounds[1,j],"seed_min":arr[:,0,j].min(),"seed_max":arr[:,0,j].max()})
                seedrows.extend({**entry,"seed":s,"value":v} for s,v in zip([0] if arr.shape[0]==1 else SEEDS,arr[:,0,j]))
        hold={}
        for name in ("slow_hold","raw_hold"):
            g=group[group.path==name]
            if not len(g):continue
            hold[name]=rms_on_draws(g,flights,weights)
            record("rmse","persistence",name,0,0,metrics(hold[name],hold[name])[None])
        table={};eff={}
        for (m,n,path),g in group[group.model!="persistence"].groupby(["model","train_steps","path"]):
            base=hold["raw_hold" if path=="C1_raw" else "slow_hold"]
            assert sorted(g.seed.unique())==SEEDS
            a=np.stack([metrics(rms_on_draws(f,flights,weights),base) for _,f in g.groupby("seed")])
            table[m,n,path]=a;record("rmse",m,path,n,0,a)
            record("gain_vs_persistence",m,path,n,0,metrics(base,base)[None]-a)
        formulas={"C1_over_C3":("C3","C1_avg"),"C2_over_C3":("C3","C2"),"C1_over_C2":("C2","C1_avg")} if c else {"D2_over_D1":("D1","D2")}
        for name,(baseline,predictor) in formulas.items():
            for n in sizes:
                for m in MODELS:
                    a=table[m,n,baseline]-table[m,n,predictor];eff[m,n,name]=a
                    record("paired_gain",m,name,n,0,a)
                gap=eff["tcn",n,name]-eff["gru",n,name]
                record("architecture_difference","TCN_minus_GRU",name,n,0,gap)
            for small,large in itertools.combinations(sizes,2):
                changes={}
                for m in MODELS:
                    changes[m]=eff[m,large,name]-eff[m,small,name]
                    record("horizon_interaction",m,name,large,small,changes[m])
                record("three_way_interaction","TCN_minus_GRU",name,large,small,changes["tcn"]-changes["gru"])
        if c or stage=="E":
            for small,large in itertools.combinations(sizes,2):
                for m in MODELS:
                    for path in (("C1_raw","C1_avg","C2","C3") if c else ("D1","D2")):
                        if (m,large,path) in table:
                            record("longer_training_gain",m,path,large,small,table[m,small,path]-table[m,large,path])
    stats=pd.DataFrame(rows);seeds=pd.DataFrame(seedrows)
    stats.to_parquet(folder/"statistics.parquet",index=False);seeds.to_parquet(folder/"seeds.parquet",index=False)
    key=list(seeds.columns[:-2])
    primary=stats[(stats.variant=="moving")&(stats.scope=="full")&(stats.horizon==2)&(stats.metric=="vD")]
    wide=seeds[(seeds.variant=="moving")&(seeds.scope=="full")&(seeds.horizon==2)&(seeds.metric=="vD")].pivot(index=key,columns="seed",values="value")
    primary.join(wide.rename(columns=lambda x:f"seed_{x}"),on=key,validate="one_to_one").to_csv(folder/"primary_vD.csv",index=False)
if __name__=="__main__":main(sys.argv[1],int(sys.argv[2]))
