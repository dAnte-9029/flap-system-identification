"""Paper insert for the architecture rankings and history gain at the supervision boundary."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from boundary_contrasts import analyze
from interactions import HERE, MODELS, OUT

PAPER=HERE/"paper"
POPS=("development","historical_holdout")
PATHS=["C1_raw","C1_avg","C2","C3"]
PATH_LABELS=["C1 raw target","C1 filtered","C2 raw history","C3 avg history"]
NAMES={"development":"Development","historical_holdout":"Historical holdout (supplemental matrix)"}

def ranks(pop):
    stats=pd.read_parquet(OUT/pop/"statistics_all.parquet")
    full=stats.query("kind=='rmse' and scope=='full' and metric=='relative_score'")
    regimes=[(25,.5),(25,2.),(100,2.)]
    fig,panels=plt.subplots(1,3,figsize=(10.4,3.4),layout="constrained",sharey=True)
    for ax,(steps,horizon) in zip(panels,regimes):
        selected=full[(full.steps==steps)&(full.horizon==horizon)]
        values=selected.pivot(index="model",columns="path",values="value").loc[MODELS,PATHS]
        assert np.isfinite(values).all().all()
        rank=values.rank(axis=0)
        ax.imshow(rank,vmin=1,vmax=5,cmap="Blues_r",aspect="auto")
        for j in range(len(PATHS)):
            for i in range(len(MODELS)):
                ax.text(j,i,f"{values.iloc[i,j]:.3f}",ha="center",va="center",color="white" if rank.iloc[i,j]<=2 else "black",fontsize=9)
        ax.set_xticks(range(4),PATH_LABELS,rotation=32,ha="right",fontsize=8)
        ax.set_yticks(range(5),[m.upper() for m in MODELS],fontsize=9)
        ax.set_title(f"{steps/50:g} s train / {horizon:g} s forecast",fontsize=10)
    fig.suptitle(f"{NAMES[pop]} | Six-axis score (lower is better)",fontsize=12)
    fig.savefig(PAPER/f"{pop}_architecture_ranks.pdf")
    plt.close(fig)

def main():
    PAPER.mkdir(exist_ok=True)
    tex=[r"\documentclass{article}",r"\usepackage[a4paper,margin=13mm]{geometry}",
         r"\usepackage{graphicx}",r"\begin{document}"]
    for pop in POPS:
        result=analyze(pop)
        result.to_csv(OUT/pop/"boundary_contrasts_complete.csv",index=False)
        official=pd.read_parquet(OUT/pop/"statistics_all.parquet")
        official=official[official.kind.eq("history")]
        keys=["model","steps","scope","start","horizon","metric"]
        values=["value","lo","hi","seed17","seed29","seed43"]
        for term in ("earlier_history_gain","later_history_gain"):
            sample=result[result.contrast.eq(term)].copy()
            earlier=term.startswith("earlier")
            sample["scope"]="full" if earlier else "interval"
            sample["start"]=0. if earlier else sample.boundary
            sample["horizon"]=sample.boundary if earlier else 2*sample.boundary
            ref=official.set_index(keys)[values].loc[sample.set_index(keys).index]
            np.testing.assert_allclose(sample[values],ref,atol=2e-10,rtol=2e-8)
        ranks(pop)
        tex.extend([r"\section*{"+NAMES[pop]+"}",r"\noindent\includegraphics[width=\linewidth]{"+pop+"_architecture_ranks.pdf}",
                    "Color ranks architectures within each column. The number is the six-axis score relative to target-matched persistence. "
                    "C1 raw is scored on raw motion. The other columns share the wingbeat-averaged target."])
        for boundary in (.5,1.):
            selected=result[(result.boundary==boundary)&(result.contrast=="later_minus_earlier")]
            tex.extend([r"\subsection*{History gain across "+f"{boundary:g} s"+"}",
                f"Gain is C3 (AVG history) RMSE minus C2 (RAW history) RMSE. "
                f"Entries give gain in ({boundary:g}, {2*boundary:g}] minus gain in (0, {boundary:g}] s. "
                "Brackets show pointwise 95 percent whole-flight paired bootstrap intervals.",
                r"\begin{center}\small\begin{tabular}{llrrr}\hline",
                r"Model & Train (s) & Velocity (m/s) & Rate (rad/s) & Six-axis score \\ \hline"])
            for (model,steps),rows in selected.groupby(["model","steps"]):
                if boundary==1. and model not in ("gru","tcn"):continue
                cells=[]
                for m in ("velocity","rate","relative_score"):
                    obs=rows[rows.metric==m].iloc[0]
                    cells.append(f"{obs.value:+.3f} [{obs.lo:+.3f}, {obs.hi:+.3f}]")
                tex.append(" & ".join([model.upper(),f"{steps/50:g}",*cells])+r" \\")
            tex.append(r"\hline\end{tabular}\end{center}")
        tex.append(r"\clearpage")
    (PAPER/"history_boundaries.tex").write_text("\n".join(tex+[r"\end{document}"])+"\n")

if __name__=="__main__": main()
