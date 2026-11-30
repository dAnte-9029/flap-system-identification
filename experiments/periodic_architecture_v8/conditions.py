"""Equal-flight conditional means and within-flight rank associations."""
from archives import HERE, members
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

models=members().query("arm=='C1' and train_steps==100")
features=["strength","stability","period_cv","slow_range","control_range"]
bins={}
rows=[]
for pop in ("development","historical_holdout"):
    windows=pd.read_parquet(HERE/(pop+"_windows.parquet"))
    for axis,g in windows.groupby("axis"):
        errors=pd.DataFrame({m:g[part.id].mean(axis=1) for m,part in models.groupby("model")})
        for m in list(errors):
            if m!="tcn":errors[m+"-tcn"]=errors[m]-errors.tcn
        for feature in features:
            x=g[feature]
            if pop=="development":bins[axis,feature]=x.quantile([1/3,2/3]).tolist()
            cuts=bins[axis,feature]
            levels=np.searchsorted(cuts,x)
            summaries={}
            for idx,label in enumerate(["low","middle","high"]):
                mask=(levels==idx)&x.notna()
                summaries[label]=errors[mask].groupby(g.flight[mask]).mean()
            summaries["high-low"]=summaries["high"]-summaries["low"]
            corrs=[]
            for flight,ix in g.groupby("flight").groups.items():
                vals=errors.loc[ix].rank()
                corrs.append(vals.corrwith(x.loc[ix].rank()).rename(flight))
            summaries["within_flight_spearman"]=pd.DataFrame(corrs)
            for tag,frame in summaries.items():
                frame=frame.dropna()
                if frame.empty:continue
                values=frame.to_numpy()
                rng=np.random.default_rng(17)
                draws=values[rng.integers(len(frame),size=(2000,len(frame)))].mean(1)
                for model,v,lo,hi in zip(frame.columns,values.mean(0),*np.quantile(draws,[.025,.975],axis=0)):
                    rows.append((pop,axis,feature,tag,model,len(frame),*cuts,v,lo,hi))
df=pd.DataFrame(rows,columns=["population","axis","feature","stat","model","flights","cut1","cut2","estimate","lower","upper"])
df.to_csv(HERE/"conditional.csv",index=False)
for pop in df.population.unique():
    fig,axs=plt.subplots(4,5,figsize=(17,10),layout="constrained")
    for i,a in enumerate(["p","q","r","vD"]):
        for j,f in enumerate(features):
            d=df.query("population==@pop and axis==@a and feature==@f and stat in ['low','middle','high']")
            d=d[~d.model.str.contains("-")].pivot(index="stat",columns="model",values="estimate")
            d.reindex(["low","middle","high"]).plot(ax=axs[i,j],legend=i==j==0,marker=".")
            axs[i,j].set(title=f if i==0 else "",ylabel=a+" MSE" if j==0 else "",xlabel="")
    fig.savefig(HERE/(pop+"_conditions.pdf"))
