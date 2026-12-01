"""Common-horizon and own-supervision contrasts from 36 archived and 18 new members."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from shared import ROOT,V8,POPS,AXES
from archives import members,study

OUT=ROOT/"e8"
KEY=["model","arm","seed","flight","train_steps"]
STRATA=["model","arm","measure","end","axis"]
AX=list(AXES)
REG=members().query("model in ['gru','tcn'] and arm in ['C1','C2','C3']")

def load(pop,folder):
    frames=[]
    for r in REG.itertuples():
        source=OUT if r.train_steps==50 else V8
        frame=pd.read_parquet(source/folder/pop/(r.id+".parquet"))
        frames.append(frame.assign(model=r.model,arm=r.arm,seed=r.seed,train_steps=r.train_steps))
    return pd.concat(frames,ignore_index=True)

def reshape(frame):
    return frame.melt(id_vars=KEY+["measure","end"],value_vars=AX,var_name="axis",value_name="value")

def measures(pop):
    native=load(pop,"native")
    archive=pd.read_parquet(study(7)/"results"/pop/"original"/"flight_mse.parquet")
    ref=archive.query("scope=='full' and variant=='moving' and path in ['C1_avg','C1_raw','C2','C3'] and model in ['tcn','gru']").copy()
    ref["arm"]=ref.path.str[:2]
    ref["readout"]=np.where(ref.path=="C1_avg","moving","native")
    ref["end"]=(ref.horizon*50).round().astype(int)
    idx=KEY+["readout","end"]
    obs=native.query("mode=='autonomous'").set_index(idx)[AX].sort_index()
    old=ref.set_index(idx)[AX].sort_index()
    pd.testing.assert_index_equal(obs.index,old.index)
    np.testing.assert_allclose(obs,old,atol=2e-8,rtol=1e-7)
    print(pop,"maximum native autonomous MSE difference from V7",abs(obs-old).max().max())
    native["measure"]=native.readout+"_"+native["mode"]
    table=reshape(native)
    def contrast(frame,field,left,right,new):
        keys=[c for c in KEY+["measure","end","axis"] if c!=field]
        a=frame[frame[field]==left].set_index(keys).value.sort_index()
        b=frame[frame[field]==right].set_index(keys).value.sort_index()
        pd.testing.assert_index_equal(a.index,b.index)
        return (a-b).rename("value").reset_index().assign(**{field:new})
    gap=contrast(table,"measure","native_autonomous","native_local","native_auto_minus_local")
    same=[]
    for mode in ("autonomous","local"):
        values=table.query("(arm=='C1' and measure==@moving) or (arm!='C1' and measure==@direct)",local_dict={"moving":"moving_"+mode,"direct":"native_"+mode}).assign(measure="common_avg_"+mode)
        same.extend([contrast(values,"arm","C2","C3","C2-C3"),contrast(values,"arm","C1","C2","C1avg-C2")])
    node=load(pop,"diagnostics").rename(columns={"mode":"measure","step_end":"end"})
    node=reshape(node)
    node_gap=contrast(node,"measure","autonomous","reset_1_state","node_auto_minus_local")
    hist=load(pop,"history").query("mode in ['full','direct'] and channel=='motion'").rename(columns={"step":"end"})
    norms=np.stack(hist["values"])
    mass=norms.sum(axis=1)
    suffix=np.where(mass>1e-10,1+(np.cumsum(norms[:,::-1],axis=1)<.95*mass[:,None]).sum(axis=1),0)
    history=[]
    for metric,val in (("mass",mass),("suffix95",suffix)):
        history.append(hist.assign(value=val,measure="history_"+hist["mode"]+"_"+metric)[KEY+["measure","end","axis","value"]])
    return pd.concat([table,gap,node,node_gap,*same,*history],ignore_index=True)

def bootstrap(frame):
    records=[]
    for key,g in frame.groupby(STRATA,sort=False):
        m=g.groupby(["flight","train_steps"]).value.mean().unstack().sort_index()
        assert m.notna().all().all() and set(m.columns)=={25,50,100}
        x=m[[25,50,100]].to_numpy()
        rng=np.random.default_rng(17)
        weights=rng.multinomial(len(m),np.ones(len(m))/len(m),size=2000)/len(m)
        draws=weights@x
        means=x.mean(axis=0)
        for absolute in ([False,True] if key[1]=="C2-C3" else [False]):
            p=np.abs(means) if absolute else means
            sample=np.abs(draws) if absolute else draws
            deltas=np.diff(p)
            bounds=np.quantile(np.diff(sample,axis=1),[.025,.975],axis=0)
            records.append((*key,"absolute population gap" if absolute else "signed",len(m),*p,*deltas,*bounds[:,0],*bounds[:,1]))
    return pd.DataFrame(records,columns=STRATA+["estimand","flights","s05","s1","s2","change_05_to_1","change_1_to_2","lo01","hi01","lo12","hi12"])

def figures(pop,summary):
    for title,measures,arm in [
        ("growth",["autonomous","reset_1_state","node_auto_minus_local"],"C1"),
        ("intervention",["reset_5_state","reset_10_state","reset_25_state","reset_50_state","reset_5_history","reset_10_history","reset_25_history","reset_50_history"],"C2"),
        ("history",["history_full_mass","history_direct_mass","history_full_suffix95","history_direct_suffix95"],"C1"),
        ("propagation",["kick_0","kick_25"],"C1"),
        ("representation",["common_avg_autonomous","common_avg_local"],"C2-C3")]:
        fig,axs=plt.subplots(len(measures),2,figsize=(8,len(measures)*1.95),layout="constrained",squeeze=False)
        for i,metric in enumerate(measures):
            for j,model in enumerate(("gru","tcn")):
                d=summary.query("measure==@metric and arm==@arm and model==@model and axis=='q' and estimand=='signed'").sort_values("end")
                assert len(d)>0
                ax=axs[i,j]
                for k,label in zip(("s05","s1","s2"),("0.5 s","1 s","2 s")):
                    ax.plot(d.end/50,d[k],label=label,marker=".")
                ax.set(title=model.upper()+" "+metric.replace("_"," "),xlabel="Forecast time (s)")
        axs[0,0].legend(title="Supervision")
        fig.savefig(OUT/f"{pop}_{title}.pdf")
        plt.close(fig)

def main():
    for pop in POPS:
        data=measures(pop)
        assert np.isfinite(data.value).all()
        data.to_parquet(OUT/f"{pop}_flight_seed_axis.parquet",index=False)
        summary=bootstrap(data)
        summary.to_csv(OUT/f"{pop}_paired.csv",index=False)
        # Equal evaluation endpoints within each triplet. Own-horizon rows are descriptive.
        own=data.query("end==train_steps and measure in ['native_autonomous','native_local','native_auto_minus_local','moving_autonomous','moving_local','common_avg_autonomous','common_avg_local']").groupby(["model","arm","measure","axis","train_steps"]).value.mean()
        own.to_csv(OUT/f"{pop}_own_horizon.csv")
        figs=summary.query("end==100 and axis=='q' and measure=='native_auto_minus_local'")
        figs[["model","arm","s05","s1","s2","change_05_to_1","change_1_to_2"]].rename(columns={"change_05_to_1":"0.5 to 1","change_1_to_2":"1 to 2"}).to_latex(OUT/f"{pop}_q.tex",index=False,float_format="%.5f")
        figures(pop,summary)
        print(pop,"flight/seed/axis rows",len(data),"two-step paired summaries",len(summary))
if __name__=="__main__": main()
