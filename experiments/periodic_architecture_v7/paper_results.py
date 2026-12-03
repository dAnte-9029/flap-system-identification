"""Build paper tables and vector error-growth panels from frozen model contrasts."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from interactions import OUT, HERE, METRICS, MODELS

PAPER=HERE/"paper"
POPS=("development","historical_holdout")
UNITS=["m/s"]*3+["rad/s"]*3+["m/s","rad/s","normalized"]
NAMES=["North velocity","East velocity","Down velocity","Roll rate","Pitch rate","Yaw rate",
       "Velocity vector","Rate vector","Six-axis score"]
REGIMES=[(25,.5),(25,2.),(100,2.)]

def latex_table(file,title,cols,rows):
    esc=lambda v:str(v).replace("_",r"\_").replace("%",r"\%")
    n=len(cols)
    lines=[r"\begin{table}[htbp]",r"\centering",r"\small",r"\caption{"+title+"}",
           r"\begin{tabular}{l"+"r"*(n-1)+"}",r"\hline"," & ".join(cols)+r" \\",r"\hline"]
    lines.extend(" & ".join(esc(v) for v in row)+r" \\" for row in rows)
    lines.extend([r"\hline",r"\end{tabular}",r"\end{table}"])
    file.write_text("\n".join(lines)+"\n")

def figures(pop,stats):
    growth=stats.query("scope=='growth' and kind=='rmse' and path in ['C2','C3']")
    colors={25:"#186189",50:"#098165",100:"#BA520C"}
    for m in MODELS:
        fig,axes=plt.subplots(3,3,figsize=(10.2,7.1),layout="constrained",sharex=True)
        for ax,metric,name,unit in zip(axes.flat,METRICS,NAMES,UNITS):
            data=growth[(growth.metric==metric)&(growth.model==m)]
            for (steps,path),g in data.groupby(["steps","path"]):
                g=g.sort_values("horizon")
                x=(g.start+g.horizon)/2
                ls="-" if path=="C2" else "--"
                ax.plot(x,g.value,ls,color=colors[steps],lw=1.25,label=f"{steps/50:g}s / "+("RAW" if path=="C2" else "AVG"))
                ax.fill_between(x,g.lo,g.hi,color=colors[steps],alpha=.09,linewidth=0)
            for steps in sorted(data.steps.unique()):
                ax.axvline(steps/50,color=colors[steps],ls=":",lw=1.)
            ax.set_title(name,fontsize=10)
            ax.set_ylabel(unit,fontsize=8)
            ax.set_xlim(0,2.02)
            ax.spines[["top","right"]].set_visible(False)
        for ax in axes[-1]: ax.set_xlabel("Forecast time (s)")
        axes[0,0].legend(fontsize=6,ncol=2)
        fig.suptitle(f"{m.upper()} | "+pop.replace("_"," ")+" | history representation")
        fig.savefig(PAPER/f"{pop}_{m}_growth.pdf")
        plt.close(fig)

def main():
    PAPER.mkdir(exist_ok=True)
    ranking=[]
    tex=[]
    for pop in POPS:
        s=pd.read_parquet(OUT/pop/"statistics_all.parquet")
        figures(pop,s)
        for metric in METRICS:
            rows=[]
            for n,h in REGIMES:
                g=s.query("scope=='full' and kind=='rmse' and metric==@metric and steps==@n and horizon==@h")
                for path in ("C1_raw","C1_avg","C2","C3"):
                    ordered=g[g.path==path].sort_values("value")
                    for rank,row in enumerate(ordered.itertuples(),1):
                        ranking.append(dict(population=pop,metric=metric,training=n/50,prediction=h,
                                            path=path,rank=rank,model=row.model,rmse=row.value,lo=row.lo,hi=row.hi))
                for m in MODELS:
                    vals=g[g.model==m].set_index("path").value
                    rows.append([f"{n/50:g} / {h:g}",m.upper(),*[f"{vals[p]:.4f}" for p in ("C1_raw","C1_avg","C2","C3")]])
            name=f"{pop}_{metric}.tex"
            latex_table(PAPER/name,f"{pop.replace('_',' ').title()}, {NAMES[METRICS.index(metric)].lower()}. Three-seed mean on equally weighted flights.",
                        ["Train / predict (s)","Model","C1 RAW",r"C1 $\to$ AVG","C2","C3"],rows)
            tex.append(name)
        for metric in METRICS:
            a=s.query("scope=='full' and horizon==2 and metric==@metric")
            rows=[]
            for m in MODELS:
                def cell(kind,steps):
                    x=a[(a.kind==kind)&(a.model==m)&(a.steps==steps)].iloc[0]
                    return f"{x.value:+.4f} [{x.lo:+.4f}, {x.hi:+.4f}]"
                rows.append([m.upper(),cell("history",25),cell("history",100),cell("history_horizon",100)])
            name=f"{pop}_{metric}_interactions.tex"
            latex_table(PAPER/name, f"{pop.replace('_',' ').title()}, RAW-history gain and its long-minus-short change. {NAMES[METRICS.index(metric)]}.",
                        ["Model","0.5 s supervision","2 s supervision","Change"],rows)
            tex.append(name)
        for metric in METRICS:
            base=s.query("scope=='full' and horizon==2 and metric==@metric")
            rows=[]
            for r in base[base.kind=="history_horizon_pair"].itertuples():
                rows.append([r.model.upper(),r.reference.upper(),f"{r.value:+.4f}",f"[{r.lo:+.4f}, {r.hi:+.4f}]",
                             f"{r.seed17:+.4f}",f"{r.seed29:+.4f}",f"{r.seed43:+.4f}"])
            name=f"{pop}_{metric}_paired_change.tex"
            latex_table(PAPER/name,f"{pop.replace('_',' ').title()}, difference between architectures in change in RAW-history gain. {NAMES[METRICS.index(metric)]}.",
                        ["First","Second","Difference","95\\% CI","Seed 17","Seed 29","Seed 43"],rows)
            tex.append(name)
            rows=[]
            for r in base[base.kind=="long_supervision"].itertuples():
                rows.append([r.model.upper(),r.path,f"{r.value:+.4f}",f"[{r.lo:+.4f}, {r.hi:+.4f}]",
                             f"{r.pct:+.1f}",f"[{r.pct_lo:+.1f}, {r.pct_hi:+.1f}]"])
            name=f"{pop}_{metric}_long_supervision.tex"
            latex_table(PAPER/name,f"{pop.replace('_',' ').title()}, benefit of extending supervision to 2 s at fixed 2 s evaluation. {NAMES[METRICS.index(metric)]}.",
                        ["Model","Path","Gain","95\\% CI","Gain (\\%)","95\\% CI (\\%)"],rows)
            tex.append(name)
    pd.DataFrame(ranking).to_csv(PAPER/"rankings.csv",index=False)
    # Experiment III is taken directly from the existing 24 residual members.
    v6=HERE.parents[2]/"periodic-dynamics-architecture-comparison-v6/experiments/periodic_architecture_v6"
    residual=[]
    for pop in POPS:
        folder=HERE.parent/"periodic_architecture_v5/results/validation" if pop==POPS[0] else v6/"results/historical_holdout"
        residual.append(pd.read_parquet(folder/"D/statistics_all.parquet").assign(population=pop))
    ds=pd.concat(residual)
    ds.to_parquet(PAPER/"experiment_iii_archived.parquet",index=False)
    for pop in POPS:
        d=ds.query("population==@pop and kind=='gain' and scope=='full' and horizon==2 and variant=='moving'")
        rows=[]
        for m in ("gru","tcn"):
            for n in (25,100):
                for r in d[(d.model==m)&(d.train_steps==n)].itertuples():
                    rows.append([m.upper(),n/50,r.metric,f"{r.value:+.4f}",f"[{r.lo:+.4f}, {r.hi:+.4f}]"])
        name=f"{pop}_residual.tex"
        latex_table(PAPER/name,f"Archived residual experiment, {pop.replace('_',' ')}. Positive values favor the residual.",
                    ["Model","Train (s)","Metric","Gain","95\% CI"],rows)
        tex.append(name)
    main_tex=[r"\documentclass{article}",r"\usepackage[a4paper,margin=14mm]{geometry}",r"\usepackage{graphicx}",r"\begin{document}"]
    for f in tex: main_tex.extend([r"\input{"+f+"}",r"\clearpage"])
    for f in sorted(PAPER.glob("*_growth.pdf")): main_tex.extend([r"\noindent\includegraphics[width=\linewidth]{"+f.name+"}",r"\clearpage"])
    (PAPER/"results.tex").write_text("\n".join(main_tex+[r"\end{document}"])+"\n")

if __name__=="__main__":main()
