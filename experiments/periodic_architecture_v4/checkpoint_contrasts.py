"""Paired change in a scientific conclusion when replacing the selected checkpoint by epoch 144."""
import itertools
import numpy as np
import pandas as pd
from phase4 import *


def load_pair(family):
    best=V3/"results/C_144" if family=="C" else OUT/"E_best_144"
    last=OUT/f"{family}_last144_144"
    return [(s,pd.read_parquet(p/"flight_mse.parquet"),pd.read_parquet(p/"statistics.parquet"))
            for s,p in (("best",best),("last144",last))]


def calculate():
    rows=[]
    for family in ("C","E"):
        datasets=load_pair(family)
        formulas = {"C2_over_C3":("C3","C2"),"C1_over_C3":("C3","C1_avg"),"C1_over_C2":("C2","C1_avg")} if family=="C" else {"D2_over_D1":("D1","D2")}
        steps=[25,50,100] if family=="C" else [25,100]
        for scope in ("full","interval"):
            for metric,axes in [("vD",["vD"]),("rate",["p","q","r"]),("velocity",["vN","vE","vD"])]:
                results={}
                for select,frame,summary in datasets:
                    group=frame.query("variant=='moving' and scope==@scope and horizon==2")
                    flights=sorted(group.flight.unique())
                    assert len(flights)==27
                    draws=np.random.default_rng(17).multinomial(27,np.full(27,1/27),2000)
                    weights=np.vstack((np.ones(27),draws))/27
                    path_rmse={}
                    for (model,n,path),g in group[group.model!="persistence"].groupby(["model","train_steps","path"]):
                        values=[]
                        for seed in SEEDS:
                            v=g[g.seed==seed].set_index("flight").loc[flights,axes].to_numpy()
                            assert v.shape==(27,len(axes)) and np.isfinite(v).all()
                            values.append(np.sqrt(weights @ v.sum(axis=1)))
                        path_rmse[model,n,path]=np.stack(values)
                    out={}
                    for contrast,(control,treated) in formulas.items():
                        for n in steps:
                            for model in MODELS:
                                a=path_rmse[model,n,control]-path_rmse[model,n,treated]
                                out["paired_gain",model,contrast,n,0]=a
                            out["architecture_difference","TCN_minus_GRU",contrast,n,0]=out["paired_gain","tcn",contrast,n,0]-out["paired_gain","gru",contrast,n,0]
                        for small,large in itertools.combinations(steps,2):
                            for model in MODELS:
                                a=out["paired_gain",model,contrast,large,0]-out["paired_gain",model,contrast,small,0]
                                out["horizon_interaction",model,contrast,large,small]=a
                            out["three_way_interaction","TCN_minus_GRU",contrast,large,small]=out["horizon_interaction","tcn",contrast,large,small]-out["horizon_interaction","gru",contrast,large,small]
                    direct=summary.query("variant=='moving' and scope==@scope and horizon==2 and metric==@metric").set_index(["kind","model","name","train_steps","reference_steps"])
                    for key,a in out.items():
                        x=a.mean(0)
                        np.testing.assert_allclose([x[0],*np.quantile(x[1:],[.025,.975])],direct.loc[key,["value","lo","hi"]].to_numpy(float),atol=1e-10,rtol=1e-10)
                    results[select]=out
                for key,selected in results["best"].items():
                    fixed=results["last144"][key]
                    delta=fixed-selected
                    values=delta.mean(0)
                    lo,hi=np.quantile(values[1:],[.025,.975])
                    kind,model,name,n,ref=key
                    row=dict(family=family,scope=scope,horizon=2,metric=metric,kind=kind,model=model,name=name,
                         train_steps=n,reference_steps=ref,best=selected[:,0].mean(),last144=fixed[:,0].mean(),
                         last_minus_best=values[0],lo=lo,hi=hi)
                    row.update({f"delta_seed_{s}":v for s,v in zip(SEEDS,delta[:,0])})
                    rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"checkpoint_sensitivity.csv",index=False)
if __name__=="__main__":calculate()
