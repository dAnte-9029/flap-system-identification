from archives import HERE
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

terms=["total","slow","harmonic","residual","slow_harmonic","slow_residual","harmonic_residual"]
records=[]
for pop in ("development","historical_holdout"):
    frame=pd.read_parquet(HERE/(pop+"_components.parquet")).query("start==0 and end==2")
    table=frame.groupby(["axis","model"])[terms].mean()
    table.round(5).to_latex(HERE/(pop+"_components.tex"),escape=True,float_format="%.5f")
    fig,axs=plt.subplots(2,3,figsize=(12,7),layout="constrained")
    for axis,ax in zip(frame.axis.unique(),axs.flat):
        table.loc[axis,["slow","harmonic","residual"]].plot.bar(ax=ax,legend=False)
        ax.set_title(axis)
        ax.set_ylabel("MSE "+("(rad/s)²" if axis in ["p","q","r"] else "(m/s)²"))
        subset=frame[frame.axis==axis].groupby(["flight","model"])[terms].mean()
        for other in sorted(set(frame.model)-{"tcn"}):
            paired=subset.xs(other,level="model")-subset.xs("tcn",level="model")
            rng=np.random.default_rng(17)
            draws=paired.values[rng.integers(len(paired),size=(2000,len(paired)))].mean(1)
            for term,val,lo,hi in zip(terms,paired.mean(),*np.quantile(draws,[.025,.975],axis=0)):
                records.append((pop,axis,other,term,val,lo,hi))
    axs.flat[0].legend()
    fig.savefig(HERE/(pop+"_components.pdf"))
pd.DataFrame(records,columns=["population","axis","competitor","component","difference","lower","upper"]).to_csv(HERE/"paired_components.csv",index=False)
