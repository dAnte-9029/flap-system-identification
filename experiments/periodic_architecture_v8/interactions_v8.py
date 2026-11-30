"""Focused repeated-measures contrasts on supervision, time and state injection."""
from evidence import *
from itertools import product

for pop in ("development","historical_holdout"):
    d=load("diagnostics",pop)
    d=d.groupby(["model","arm","train_steps","flight","mode","step_end"])[axes].mean()
    for m,arm in product(d.index.levels[0],("C1","C2","C3")):
        s=d.loc[m,arm,25]
        l=d.loc[m,arm,100]
        for k in ("kick_0","kick_25"):
            gain=lambda f: np.sqrt(f.xs((k,100),level=("mode","step_end")).sum(axis=1))
            paired(gain(s)-gain(l),pop,k+"_norm_short_minus_long",m,arm,"all")
        for a in axes:
            def growth(f,mode):
                v=f.xs(mode,level="mode")[a]
                return v.xs(100,level="step_end")-v.xs(20,level="step_end")
            auto=growth(s,"autonomous")
            local=growth(s,"reset_1_state")
            for name,v in (("short_late_minus_early_auto",auto),("short_late_minus_early_local",local),("short_excess_growth",auto-local),("short_excess_over_half_growth",.5*auto-local)):
                paired(v,pop,name,m,arm,a)
            if arm=="C2":
                for n in (25,100):
                    f=d.loc[m,"C2",n]-d.loc[m,"C3",n]
                    v=f.xs(100,level="step_end")[a]
                    for tag in ("autonomous","reset_1_state","reset_25_state","reset_25_history"):
                        paired(v.xs(tag,level="mode"),pop,f"history_C2_minus_C3_{tag}_{n}",m,"AVG",a)
    fig,axs=plt.subplots(2,5,figsize=(16,6),layout="constrained")
    for j,m in enumerate(d.index.levels[0]):
        for i,n in enumerate((25,100)):
            v=d.loc[m,"C1",n].groupby("mode").q.mean()
            for kind in ("state","history"):
                x=np.array([5,10,25,50])
                axs[i,j].plot(x/50,np.sqrt([v[f"reset_{k}_{kind}"] for k in x]),label=kind,marker=".")
            axs[i,j].axhline(np.sqrt(v.autonomous),color="black",linestyle="--",label="autonomous")
            axs[i,j].set(title=f"{m} {n/50}s",xlabel="Reset interval (s)",ylabel="q RMSE (rad/s)")
    axs[0,0].legend()
    fig.savefig(HERE/(pop+"_reset_spacing.pdf"))
    plt.close(fig)
pd.DataFrame(effects,columns=["population","contrast","model","arm","axis","flights","estimate","lower","upper"]).to_csv(HERE/"interaction_effects.csv",index=False)
