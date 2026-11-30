from archives import HERE,members,study
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

models=members().rename(columns={"id":"member"})
for pop in ("development","historical_holdout"):
    bands=pd.read_parquet(HERE/(pop+"_harmonics.parquet")).merge(models[["member","seed","model"]],on="member",validate="many_to_one")
    tbl=bands.groupby(["axis","metric","order","model"]).value.mean().unstack()
    tbl.to_csv(HERE/(pop+"_harmonic_summary.csv"))
    tbl.round(5).to_latex(HERE/(pop+"_harmonics.tex"),escape=True,float_format="%.5f")
    fig,axs=plt.subplots(2,6,figsize=(17,6),layout="constrained")
    for j,a in enumerate(["p","q","r","vD","vN","vE"]):
        for i,metric in enumerate(("amplitude_mae","phase_cosine_loss")):
            tbl.loc[a,metric].plot(ax=axs[i,j],marker="o",legend=i==j==0)
            axs[i,j].set(title=a,xlabel="Harmonic order",xticks=[1,2,3],ylabel=metric if j==0 else "")
    fig.savefig(HERE/(pop+"_harmonic_orders.pdf"))
    d=pd.read_parquet(HERE/(pop+"_components.parquet"))
    ref=pd.concat([pd.read_parquet(study(7)/"results"/pop/g/"flight_mse.parquet") for g in ("original","supplement")])
    ref=ref.query("variant=='moving' and scope=='full' and path=='C1_raw' and train_steps==100 and horizon==2")
    keys=["flight","model","seed"]
    orig=ref.melt(id_vars=keys,value_vars=["p","q","r","vD","vN","vE"],var_name="axis").set_index(keys+["axis"]).value
    calc=d.query("start==0 and end==2").set_index(keys+["axis"]).total.reindex(orig.index)
    np.testing.assert_allclose(calc,orig,atol=2e-9)
    print(pop,"E1 V7 max MSE difference",abs(calc-orig).max())
    fig,axs=plt.subplots(3,6,figsize=(17,8),layout="constrained")
    for j,a in enumerate(["p","q","r","vD","vN","vE"]):
        g=d[(d.axis==a)&~((d.start==0)&(d.end==2))].groupby(["end","model"])
        for i,term in enumerate(("slow","harmonic","residual")):
            g[term].mean().unstack().plot(ax=axs[i,j],marker="o",legend=i==j==0)
            axs[i,j].set(title=a if i==0 else "",xlabel="Interval end (s)",ylabel=term+" MSE" if j==0 else "")
    fig.savefig(HERE/(pop+"_components_time.pdf"))
    plt.close("all")
