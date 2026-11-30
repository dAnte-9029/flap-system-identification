"""Keep flight and seed strata for the conditional comparisons."""
from archives import HERE,members
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

cuts=pd.read_csv(HERE/"conditional.csv")
models=members().query("train_steps==100 and arm=='C1'").set_index("id")
for pop in ("development","historical_holdout"):
    windows=pd.read_parquet(HERE/(pop+"_windows.parquet"))
    records=[]
    for (axis,feature),g in cuts[cuts.population==pop].groupby(["axis","feature"]):
        data=windows[windows.axis==axis].copy()
        data["bin"]=np.searchsorted([g.cut1.iloc[0],g.cut2.iloc[0]],data[feature])
        grouped=data.dropna(subset=[feature]).groupby(["flight","bin"])
        mse=grouped[list(models.index)].mean().rename_axis(columns="member").stack().rename("mse").reset_index()
        mse=mse.merge(grouped.size().rename("windows").reset_index(),on=["flight","bin"])
        records.append(mse.assign(axis=axis,feature=feature))
    pd.concat(records).merge(models[["model","seed"]],left_on="member",right_index=True).to_parquet(HERE/(pop+"_conditional_members.parquet"),index=False)
    fig,axs=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    for a,ax in zip(("p","q","r","vD"),axs.flat):
        frame=cuts.query("population==@pop and axis==@a and stat=='high-low' and model.str.endswith('-tcn')",engine="python")
        features=sorted(frame.feature.unique())
        for i,(m,sub) in enumerate(frame.groupby("model")):
            sub=sub.set_index("feature").loc[features]
            x=np.arange(len(sub))+.15*(i-1.5)
            ax.errorbar(x,sub.estimate,yerr=[sub.estimate-sub.lower,sub.upper-sub.estimate],fmt=".",label=m)
        ax.axhline(0,color="grey",lw=.7)
        ax.set(xticks=range(len(features)),xticklabels=features,title=a,ylabel="High minus low paired MSE gap")
        ax.tick_params(axis="x",labelrotation=20)
    axs[0,0].legend(fontsize=8)
    fig.savefig(HERE/(pop+"_relative_conditions.pdf"))
    plt.close(fig)
