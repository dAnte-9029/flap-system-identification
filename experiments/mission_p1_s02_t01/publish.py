"""Check compact outputs, contrast averaging gains and render figures."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from interface import cfg, np, pd

dest = Path(sys.argv[1])
scores, groups, ci = [pd.read_csv(dest/(n+".csv.gz")) for n in ("scores","groups","intervals")]
assert not scores.duplicated(["support","model","period","axis"]).any()
assert len(scores) == (23+7)*57*9
s = scores.pivot(index=["support","model","axis"],columns="period",values="mse")
def close(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-8,atol=1.1e-9)
close(s.far,s.mean2+s.centered)
for p,(i,j) in cfg["bands"].items():
    close(s[p],s[[str(k*20+20) for k in range(i,j)]].mean(axis=1))
for support in cfg["support"]:
    assert max(abs(s.loc[(support,"F"),"far"]-s.loc[(support,"W"),"far"])) < 1e-6
close(groups.gain,groups.ref-groups.candidate)
close(groups.delta,groups.candidate_root-groups.ref_root)
daily = groups[groups.unit.str.startswith("2026-")].pivot(
    index=["support","period","axis","unit"],columns="model",values="gain")
close(daily["B4-vs-W"],daily["B4single-vs-W"]+daily["B4-vs-B4single"])
close(daily["B4-vs-WW"],daily["B4-vs-W"]-daily["WW-vs-W"])
assert (daily[["B4-vs-B4single","WW-vs-WWsingle","X-vs-Xsingle"]] >= -1e-10).all().all()
weights = np.random.default_rng(cfg["rng"]).multinomial(12,np.full(12,1/12),cfg["draws"])/12
contrast = []
for key,a in daily.groupby(level=[0,1,2]):
    assert len(a)==12
    for other in ("WW","X"):
        diff = (a["B4-vs-B4single"]-a[f"{other}-vs-{other}single"]).values
        contrast.append((*key,other,diff.mean(),*np.quantile(weights@diff,cfg["quantiles"])))
pd.DataFrame(contrast,columns="support period axis other B4_minus_other lo hi".split()).to_csv(
    dest/"averaging.csv",index=False,float_format="%.9g",mode="x")

plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":9})
fig,axs = plt.subplots(2,2,figsize=(10,6),layout="constrained")
colors = {"W":"#4e5d70","B4":"#bf5120","WW":"#007a75","F":"#7350a6","ridge_BLHR":"#ab8126"}
t = np.arange(20,1001,20)
for ax,axis,unit in zip(axs[0],["vel","rate"],["Velocity (m/s)","Body rate (rad/s)"]):
    for model,c in colors.items():
        a = s.loc[("TS",model,axis),list(map(str,t))]
        ax.plot(t,np.sqrt(a),label=model,color=c,ls="--" if model=="F" else "-")
    ax.set(xlabel="Lead (ms)",ylabel="RMSE",title=unit,xlim=(20,1000))
    ax.axvspan(510,1000,color="#eef2f6",zorder=-2)
axs[0,0].legend(frameon=False,ncol=2,fontsize=8)
for ax,p,title in zip(axs[1],["mean2","centered"],["Squared window mean","Time-centered error"]):
    d = daily.loc[("TS",p,"xy")]
    for offset,model in [(-.18,"B4"),(.18,"WW")]:
        ax.bar(np.arange(12)+offset,1000*d[model+"-vs-W"],.36,color=colors[model])
    ax.axhline(0,lw=.7,color="black")
    ax.set_xticks(range(12),[x[-2:] for x in d.index])
    ax.set(xlabel="September day",ylabel="Gain vs W (10⁻³ m²/s²)",title="Far xy  /  "+title,ylim=(-5.5,6))
fig.suptitle("TS   |   4,082 origins   •   equal days   •   frozen predictions",fontsize=13)
fig.savefig(dest/"results.png",dpi=155)
