"""Paired flight effects on fixed-seed means, with reproducible publication figures."""
from archives import HERE,members,study
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

axes=["vN","vE","vD","p","q","r"]
registry=members().set_index("id")
effects=[]


def load(folder,pop):
    frames=[]
    for file in (HERE/folder/pop).glob("*.parquet"):
        m=registry.loc[file.stem]
        frames.append(pd.read_parquet(file).assign(model=m.model,arm=m.arm,seed=m.seed,train_steps=m.train_steps))
    return pd.concat(frames,ignore_index=True)


def paired(series,pop,kind,model,arm,axis):
    values=series.dropna().to_numpy()
    assert len(values)>1
    rng=np.random.default_rng(17)
    draws=values[rng.integers(len(values),size=(2000,len(values)))].mean(1)
    effects.append((pop,kind,model,arm,axis,len(values),values.mean(),*np.quantile(draws,[.025,.975])))


def state_summary(pop):
    d=load("diagnostics",pop)
    assert len(d[["model","arm","seed","train_steps"]].drop_duplicates())==90
    d=d.groupby(["model","arm","train_steps","flight","mode","step_end"])[axes].mean()
    fig,ax=plt.subplots(2,5,figsize=(16,6),layout="constrained")
    for m,model in enumerate(sorted(set(d.index.get_level_values("model")))):
        for i,n in enumerate((25,100)):
            frame=d.loc[model,"C1",n].groupby(["mode","step_end"]).mean()
            for mode in ("autonomous","reset_1_state","reset_5_state","reset_10_state","reset_25_state","reset_50_state"):
                f=frame.loc[mode]
                ax[i,m].plot(f.index/50,np.sqrt(f.q),label=mode)
            ax[i,m].set(title=model+" "+str(n/50)+" s",xlabel="Time (s)",ylabel="q RMSE (rad/s)")
    ax[0,0].legend(fontsize=6)
    fig.savefig(HERE/(pop+"_resets.pdf"))
    fig,ax=plt.subplots(2,5,figsize=(16,6),layout="constrained")
    for m,model in enumerate(sorted(set(d.index.get_level_values("model")))):
        for i,mode in enumerate(("kick_0","kick_25")):
            for arm in ("C1","C2","C3"):
                for n in (25,100):
                    f=d.loc[model,arm,n].xs(mode,level="mode").groupby("step_end").mean()
                    ax[i,m].plot(f.index/50,np.sqrt(f.sum(axis=1)),label=f"{arm} {n/50}s")
            ax[i,m].set(title=model+" "+mode,xlabel="Time (s)",ylabel="Normalized gain")
    ax[0,0].legend(fontsize=6)
    fig.savefig(HERE/(pop+"_propagation.pdf"))
    last=d.xs(100,level="step_end")
    for model,arm in last.index.droplevel(["train_steps","flight","mode"]).unique():
        short=last.loc[model,arm,25]
        long=last.loc[model,arm,100]
        for a in axes:
            def mode(f,m):return f.xs(m,level="mode")[a]
            for name,val in (
                ("short_auto_minus_local",mode(short,"autonomous")-mode(short,"reset_1_state")),
                ("short_minus_long_auto",mode(short,"autonomous")-mode(long,"autonomous")),
                ("short_minus_long_local",mode(short,"reset_1_state")-mode(long,"reset_1_state")),
                ("short_minus_long_propagation_gap",mode(short,"autonomous")-mode(short,"reset_1_state")-mode(long,"autonomous")+mode(long,"reset_1_state")),
                ("short_minus_long_kick0_gain_squared",mode(short,"kick_0")-mode(long,"kick_0")),
                ("short_minus_long_kick25_gain_squared",mode(short,"kick_25")-mode(long,"kick_25")),
                ("short_state_minus_reencode_0.5s",mode(short,"reset_25_state")-mode(short,"reset_25_history")),
                ("long_state_minus_reencode_0.5s",mode(long,"reset_25_state")-mode(long,"reset_25_history"))):
                paired(val,pop,name,model,arm,a)
    plt.close("all")


def native_summary(pop):
    d=load("native",pop)
    ref=pd.concat([pd.read_parquet(study(7)/"results"/pop/g/"flight_mse.parquet") for g in ("original","supplement")])
    ref=ref.query("variant=='moving' and scope=='full' and train_steps in [25,100] and path in ['C1_avg','C1_raw','C2','C3']").copy()
    ref["arm"]=ref.path.str[:2]
    ref["readout"]=np.where(ref.path=="C1_avg","moving","native")
    ref["end"]=(ref.horizon*50).round().astype(int)
    keys=["flight","model","arm","train_steps","seed","readout","end"]
    base=d.query("mode=='autonomous'").set_index(keys)[axes].sort_index()
    orig=ref.set_index(keys)[axes].sort_index()
    pd.testing.assert_index_equal(orig.index,base.index)
    np.testing.assert_allclose(base,orig,atol=2e-5,rtol=5e-4)
    print(pop,"native_max_abs",abs(base-orig).max().max(),flush=True)
    avg=d.query("end==100 and (arm!='C1' or readout=='moving')").groupby(["model","train_steps","arm","flight","mode"])[axes].mean()
    for model in avg.index.get_level_values("model").unique():
        for n in (25,100):
            for arm1,arm2 in (("C1","C2"),("C2","C3")):
                for a in axes:
                    diff=avg.loc[model,n,arm1][a]-avg.loc[model,n,arm2][a]
                    au=diff.xs("autonomous",level="mode")
                    loc=diff.xs("local",level="mode")
                    for tag,val in (("auto",au),("local",loc),("interaction",au-loc)):
                        paired(val,pop,f"avg_{arm1}_minus_{arm2}_{n}_{tag}",model,"AVG",a)
    for model in avg.index.get_level_values("model").unique():
        for mode in ("autonomous","local"):
            def gap(n):
                return (avg.loc[model,n,"C2"]-avg.loc[model,n,"C3"]).xs(mode,level="mode")
            for a in axes:
                paired((gap(25)-gap(100))[a],pop,"AVG_history_supervision_interaction_"+mode,model,"AVG",a)
    table=d.groupby(["model","arm","train_steps","readout","mode","end"])[axes].mean()
    table.to_csv(HERE/(pop+"_native_summary.csv"))
    table.xs(100,level="end").rename_axis(index={"train_steps":"training steps"}).round(5).to_latex(HERE/(pop+"_native.tex"),escape=True,float_format="%.5f")


def history_summary(pop,folder="history"):
    d=load(folder,pop)
    # Each row contains one flight mean. The impulse norms are already in shared normalized coordinates.
    grad=d[d["mode"].isin(["direct","full"]) & (d.channel=="motion")].copy()
    mat=np.stack(grad["values"])
    sums=mat.sum(1)
    # Smallest suffix capturing 95 percent of gradient mass. No numerical support below 1e-10.
    grad["nodes95"]=np.where(sums>1e-10,1+(mat[:,::-1].cumsum(1)<.95*sums[:,None]).sum(1),0)
    grad["mass"]=sums
    for (m,arm,a,mode,k),g in grad.groupby(["model","arm","axis","mode","step"]):
        if k not in (25,100):continue
        for metric in ("nodes95","mass"):
            f=g.groupby(["flight","train_steps"])[metric].mean().unstack()
            if 25 in f and 100 in f:
                paired(f[25]-f[100],pop,f"history_{mode}_{k}_{metric}_short_minus_long",m,arm,a)
    summary=grad.query("axis=='q' and arm=='C1' and step==100").groupby(["model","train_steps","mode"])[["mass","nodes95"]].mean()
    summary.rename_axis(index={"train_steps":"training steps"}).round(4).to_latex(HERE/(pop+"_history.tex"),escape=True,float_format="%.4f")
    grad.drop(columns="values").to_parquet(HERE/(pop+"_receptive_field.parquet"),index=False)
    fig,axs=plt.subplots(4,5,figsize=(16,10),layout="constrained")
    for j,m in enumerate(sorted(grad.model.unique())):
        for i,(mode,n) in enumerate([(k,s) for k in ("direct","full") for s in (25,100)]):
            g=grad.query("model==@m and arm=='C1' and mode==@mode and train_steps==@n")
            vals=np.stack([np.stack(part["values"]).mean(0) for _,part in g.groupby("step")])
            im=axs[i,j].pcolormesh(np.linspace(-.41,.01,22),np.arange(6)-.5,np.log10(vals.clip(1e-8)),vmin=-8,vmax=1,shading="flat")
            axs[i,j].invert_yaxis()
            axs[i,j].set(title=f"{m} {mode} {n/50}s",xlabel="History time (s)",yticks=range(5),yticklabels=[".02",".2",".5","1","2"])
    fig.colorbar(im,ax=axs,label="log10 normalized sensitivity")
    fig.savefig(HERE/(pop+"_history.pdf"))
    pert=d[~d["mode"].isin(["direct","full"])].copy()
    fig,axs=plt.subplots(3,5,figsize=(16,8),layout="constrained")
    for j,m in enumerate(sorted(grad.model.unique())):
        for i,arm in enumerate(("C1","C2","C3")):
            view=pert.query("model==@m and arm==@arm and axis=='q'")
            for (n,offset),g in view.groupby(["train_steps","offset"]):
                y=np.stack(g["values"]).mean(0)
                axs[i,j].plot(np.arange(1,101)/50,y,label=f"{n/50}s nodes {offset}-{offset+6}")
            axs[i,j].set(title=f"{m} {arm}",xlabel="Time (s)",ylabel="Normalized |Δq|")
    axs[0,0].legend(fontsize=6)
    fig.savefig(HERE/(pop+"_history_perturbations.pdf"))
    pert["response"]=np.stack(pert["values"])[:,-10:].mean(1)
    pert.drop(columns="values").to_parquet(HERE/(pop+"_history_perturbations.parquet"),index=False)
    for (model,arm,a),g in pert.groupby(["model","arm","axis"]):
        f=g.groupby(["flight","train_steps"]).response.mean().unstack()
        if 25 in f and 100 in f:paired(f[25]-f[100],pop,"history_perturb_short_minus_long",model,arm,a)
    plt.close("all")


if __name__=="__main__":
    import sys
    name=sys.argv[1]
    for pop in ("development","historical_holdout"):
        {"native":native_summary,"state":state_summary,"history":history_summary}[name](pop)
    pd.DataFrame(effects,columns=["population","contrast","model","arm","axis","flights","estimate","lower","upper"]).to_csv(HERE/(name+"_effects.csv"),index=False)
