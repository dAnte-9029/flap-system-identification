"""Compare independent validation reconstruction to immutable Phase II–IV scored records."""
import numpy as np
import pandas as pd
from frozen import *

PER=["flight","path","model","seed","train_steps","variant","scope","start","horizon"]
MET=["kind","name","model","train_steps","reference_steps","metric","variant","scope","start","horizon"]
ALIASES={"RAW":"C1_raw","RAW_to_AVG":"C1_avg","AVG":"C3","B1":"C2","B2":"C3"}

def main():
    folder=OUT/"validation"; checks=[]
    def match(old,new,key,cols,reason):
        want=old.set_index(key)[cols];actual=new.set_index(key)[cols]
        assert want.index.is_unique and actual.index.is_unique
        actual=actual.loc[want.index]
        np.testing.assert_allclose(want,actual,rtol=2e-8,atol=2e-10,equal_nan=True)
        checks.append(dict(check=reason,rows=len(want),values=len(cols)*len(want),
                           maximum_absolute_difference=float(np.nanmax(abs(want.to_numpy()-actual.to_numpy())))))
    for label,src,family in [("II_A",V2/"results/A","C"),("II_B",V2/"results/B","C"),
                             ("III_C",V3/"results/C_144","C"),("IV_E",V4/"results/E_best_144","D")]:
        old=pd.read_parquet(src/"flight_mse.parquet");new=pd.read_parquet(folder/family/"flight_mse.parquet")
        st=pd.read_parquet(folder/family/"statistics_all.parquet")
        if label in ("II_A","II_B"):
            old["train_steps"]=np.where(old.model=="persistence",0,25)
            old["path"]=old.path.replace(ALIASES)
            scores=pd.read_parquet(src/"metrics.parquet").rename(columns={"path":"name"})
            scores["name"]=scores.name.replace(ALIASES)
            scores=scores.assign(kind="rmse",reference_steps=0,train_steps=np.where(scores.model=="persistence",0,25))
            paired=pd.read_parquet(src/"paired.parquet")
            k="direct_AVG_gain" if label=="II_A" else "RAW_history_gain"
            p=paired[paired.kind==k].copy().assign(kind="gain",name=k,train_steps=25,reference_steps=0)
            p["model"]=p["first"]
            scores=pd.concat([scores,p],ignore_index=True)
            seeds=pd.read_parquet(src/"paired_seeds.parquet")
            s=seeds[seeds.kind==k].copy().assign(kind="gain",name=k,train_steps=25,reference_steps=0)
            s["model"]=s["first"]
        else:
            scores=pd.read_parquet(src/"statistics.parquet")
            s=pd.read_parquet(src/"seeds.parquet")
            def normalize(df):
                df=df[df.kind!="longer_training_gain"].copy()
                flip=df.name.eq("C1_over_C3")
                if "lo" in df:df.loc[flip,["lo","hi"]]=-df.loc[flip,["hi","lo"]].to_numpy()
                df.loc[flip,"value"]*=-1
                df["name"]=df.name.replace({"C1_over_C3":"direct_AVG_gain","C2_over_C3":"RAW_history_gain","D2_over_D1":"residual_gain"})
                df["kind"]=df.kind.replace({"paired_gain":"gain","gain_vs_persistence":"gain_vs_hold","architecture_difference":"architecture_interaction"})
                return df
            scores=normalize(scores);s=normalize(s)
        match(old,new,PER,AXES,label+" flight MSE")
        match(scores,st,MET,["value","lo","hi"],label+" RMSE and paired intervals")
        for seed in SEEDS:
            seedframe=s[s.seed==seed].rename(columns={"value":f"seed_{seed}"})
            match(seedframe,st,MET,[f"seed_{seed}"],label+f" seed {seed}")
    pred=pd.read_csv(folder/"predictions.csv").merge(pd.read_csv(OUT/"frozen_models.csv"),on="id",validate="one_to_one")
    assert len(pred)==105 and pred.prediction_sha256.eq(pred.validation_prediction_sha256).all()
    pd.DataFrame(checks).to_csv(OUT/"validation_replay.csv",index=False)
    dump(OUT/"validation_replay.json",dict(models=len(pred),exact_prediction_file_hashes=105,checks=len(checks),
            flight_mse_rows=sum(x["rows"] for x in checks if "flight MSE" in x["check"]),
            max_flight_mse_diff=max(x["maximum_absolute_difference"] for x in checks if "flight MSE" in x["check"]),
            max_statistics_diff=max(x["maximum_absolute_difference"] for x in checks if "flight MSE" not in x["check"])))
if __name__=="__main__":main()
