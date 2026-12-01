"""Vector correlation matrices, effect intervals and binned partial-residual plots."""
from regression import *
import matplotlib.pyplot as plt

labels = {"strength":"Periodic fraction","harmonic_rms":"Harmonic RMS","within_rms":"Within-beat RMS",
          "stability":"Beat correlation","frequency_hz":"Beat frequency","period_cv":"Period CV",
          "slow_range":"Slow range","control_range":"Control range","motion_rms":"Motion RMS"}
titles = ["Development","Historical holdout"]
colors = ["#276B83","#AE4F24"]
effects = pd.read_parquet(OUT/"effects.parquet").query("reference=='transformer' and axis=='q' and spec=='primary' and stat=='standardized'")
corr = pd.read_csv(OUT/"correlations.csv").query("axis=='q'")
fig, axs = plt.subplots(2,2,figsize=(10,9),layout="constrained")
for i,pop in enumerate(POPS):
    for j,method in enumerate(["pearson","spearman"]):
        cm=corr.query("population==@pop and method==@method").pivot(index="row",columns="col",values="r").loc[FEATURES,FEATURES]
        ax=axs[i,j]
        artist=ax.pcolormesh(np.arange(10)-.5,np.arange(10)-.5,cm.values,vmin=-1,vmax=1,cmap="RdBu_r")
        ax.invert_yaxis()
        ax.set(xticks=range(9),xticklabels=[labels[f] for f in FEATURES],
               yticks=range(9),yticklabels=[labels[f] for f in FEATURES],title=titles[i]+" · "+method)
        ax.tick_params(axis="x",labelrotation=65,labelsize=8)
colorbar=fig.colorbar(artist,ax=axs,label="Correlation")
colorbar.solids.set_rasterized(False)
fig.savefig(OUT/"q_feature_correlations.pdf")
plt.close(fig)

fig,axs=plt.subplots(1,3,figsize=(12,5),sharey=True,layout="constrained")
for j,metric in enumerate(METRICS):
    for i,pop in enumerate(POPS):
        g=effects.query("metric==@metric and population==@pop").set_index("feature").loc[PRIMARY]
        axs[j].errorbar(g.estimate,np.arange(len(g))+(i-.5)*.17,
                        xerr=[g.estimate-g.lower,g.upper-g.estimate],fmt="o",ms=4,color=colors[i],label=titles[i])
    axs[j].axvline(0,color="gray",lw=.8)
    axs[j].set(title=["MSE difference","Relative reduction","Stabilized log ratio"][j],
               yticks=range(len(g)),yticklabels=[labels[f] for f in PRIMARY],xlabel="Standardized coefficient")
axs[0].legend(fontsize=8)
fig.savefig(OUT/"q_adjusted_coefficients.pdf")
plt.close(fig)
paper=effects.copy()
paper["effect"]=[f"{v:.2f} [{lo:.2f}, {hi:.2f}]" for v,lo,hi in zip(paper.estimate,paper.lower,paper.upper)]
paper["feature"]=paper.feature.map(labels)
paper["population"] = paper.population.map(dict(zip(POPS, titles)))
table = paper.pivot(index=["population","feature"], columns="metric", values="effect")
table = table[METRICS].rename(columns={"mse_gap":"MSE gap","relative":"Relative reduction","log_ratio":"Log ratio"})
table.rename_axis(index=["Cohort","Feature"],columns=None).to_latex(OUT/"q_coefficients.tex",escape=True)

scales=pd.read_csv(OUT/"development_scales.csv").query("axis=='q' and reference=='transformer'").set_index("variable")
cuts=None
bins=[]
fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
for i,pop in enumerate(POPS):
    d=pd.read_parquet(OUT/f"{pop}_windows.parquet").query("axis=='q'").reset_index(drop=True)
    z=(d[PRIMARY]-scales.dev_mean[PRIMARY])/scales.dev_sd[PRIMARY]
    y=outcomes(seed_errors(d,"transformer"),seed_errors(d,"tcn"),scales.eps.iloc[0]).mean(1)[:,1:]
    cols=["relative","log_ratio"]
    frame=pd.concat([z,pd.DataFrame(y,columns=cols)],axis=1)
    centered=frame-frame.groupby(d.flight).transform("mean")
    controls=centered[[f for f in PRIMARY if f!="strength"]].to_numpy()
    target=centered[["strength",*cols]].to_numpy()
    w=weights(d.flight)
    fit_coef=np.linalg.lstsq(controls*np.sqrt(w[:,None]),target*np.sqrt(w[:,None]),rcond=None)[0]
    residual=target-controls@fit_coef
    if cuts is None:cuts=quantiles(residual[:,0],w,[.2,.4,.6,.8])
    levels=np.searchsorted(cuts,residual[:,0])
    for k in range(5):
        mask=levels==k
        g=pd.DataFrame(residual[mask],columns=["x",*cols]).groupby(d.flight.to_numpy()[mask]).mean()
        for j,col in enumerate(cols):
            vals=g[col].to_numpy()
            dist=vals[np.random.default_rng(17).integers(len(vals),size=(2000,len(vals)))].mean(1)
            lo,hi=np.quantile(dist,[.025,.975])
            bins.append((pop,k,g.x.mean(),col,len(g),mask.sum(),vals.mean(),lo,hi))
    for j,col in enumerate(cols):
        v=np.array([(r[2],r[6],r[7],r[8]) for r in bins if r[0]==pop and r[3]==col])
        axs[j].errorbar(v[:,0],v[:,1],yerr=[v[:,1]-v[:,2],v[:,3]-v[:,1]],fmt="o-",ms=4,
                        color=colors[i],label=titles[i])
        axs[j].axhline(0,color="gray",lw=.6)
        axs[j].set(xlabel="Periodic fraction residual (development SD)",ylabel="Adjusted "+col.replace("_"," "))
axs[0].legend()
fig.savefig(OUT/"q_relative_performance.pdf")
pd.DataFrame(bins,columns=["population","dev_bin","x","metric","flights","windows","estimate","lower","upper"]).to_csv(OUT/"relative_bins.csv",index=False)
pd.DataFrame({"dev_cut":cuts}).to_csv(OUT/"relative_cutpoints.csv",index=False)
print("Three vector PDF figures and one booktabs table generated.")
