"""Use the archived D/E prediction trajectories to extend the time-resolved appendix."""
import numpy as np
import pandas as pd
from interactions import OUT, METRICS, AXES, SEEDS
from paper_results import PAPER, POPS, NAMES, UNITS, plt

def main(pop):
    directory=OUT/pop
    frame=pd.read_parquet(directory/"original_residual/flight_mse.parquet").query("scope=='growth'")
    flights=sorted(frame.flight.unique())
    n=len(flights)
    w=np.vstack([np.ones(n),np.random.default_rng(17).multinomial(n,np.full(n,1/n),2000)])/n
    rows=[]
    for (lo,hi),g in frame.groupby(["start","horizon"]):
        def rms(part):
            return np.sqrt(w@part.set_index("flight").loc[flights,AXES].to_numpy())
        hold=rms(g[g.path=="slow_hold"])
        for (m,steps),model in g[g.model!="persistence"].groupby(["model","train_steps"]):
            values={}
            for arm in ("D1","D2"):
                paths=[]
                for seed in SEEDS:
                    x=rms(model[(model.path==arm)&(model.seed==seed)])
                    paths.append(np.column_stack((x,np.linalg.norm(x[:,:3],axis=1),np.linalg.norm(x[:,3:],axis=1),(x/hold).mean(axis=1))))
                values[arm]=np.stack(paths)
            values["D1_minus_D2"]=values["D1"]-values["D2"]
            for arm,a in values.items():
                avg=a.mean(axis=0)
                lower,upper=np.quantile(avg[1:],[.025,.975],axis=0)
                for j,metric in enumerate(METRICS):
                    rows.append(dict(model=m,steps=steps,path=arm,start=lo,horizon=hi,metric=metric,value=avg[0,j],
                        lo=lower[j],hi=upper[j],seed17=a[0,0,j],seed29=a[1,0,j],seed43=a[2,0,j]))
    s=pd.DataFrame(rows)
    s.to_parquet(directory/"residual_growth.parquet",index=False)
    PAPER.mkdir(exist_ok=True)
    for model in ("gru","tcn"):
        fig,axes=plt.subplots(3,3,figsize=(10.2,7.1),layout="constrained",sharex=True)
        for ax,metric,title,unit in zip(axes.flat,METRICS,NAMES,UNITS):
            for steps,col in [(25,"#186189"),(100,"#BA520C")]:
                a=s.query("model==@model and steps==@steps and metric==@metric and path=='D1_minus_D2'")
                x=(a.start+a.horizon)/2
                ax.plot(x,a.value,color=col,label=f"{steps/50:g} s")
                ax.fill_between(x,a.lo,a.hi,color=col,alpha=.15)
                ax.axvline(steps/50,color=col,ls=":",lw=.9)
            ax.axhline(0,color="0.4",lw=.7)
            ax.set(title=title,ylabel=unit,xlim=(0,2.02))
        axes[0,0].legend(fontsize=7)
        for ax in axes[-1]:ax.set_xlabel("Forecast time (s)")
        fig.suptitle(f"{model.upper()} | {pop.replace('_',' ')} | gain from residual history")
        fig.savefig(PAPER/f"{pop}_{model}_residual_growth.pdf")
        plt.close(fig)

if __name__=="__main__":
    for pop in POPS:main(pop)
