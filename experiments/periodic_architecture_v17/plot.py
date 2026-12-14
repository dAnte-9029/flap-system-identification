"""Opening figure for the four C2 training horizons."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
MODELS = ["tcn","transformer","gru","lstm","mlp"]
NAMES = ["TCN","Transformer","GRU","LSTM","MLP"]
INK = "#142c42"
COLORS = ["#207e91","#315ab0","#a45923"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,
                     "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"pdf.fonttype":42})


def load(pop):
    d = ROOT/"results"/pop
    def read(file):
        return pd.read_csv(d/file).query("metric=='relative_score' and path=='C2'")
    scores = read("performance_and_ranks.csv").pivot(index="model",columns="steps",values="value").loc[MODELS]
    gains = read("paired_contrasts.csv").query("kind=='gain'").set_index(["steps","model"])
    return scores.to_numpy(), [gains.loc[k].loc[MODELS] for k in (50,75,100)]


def main():
    panels = [load(pop) for pop in ("development","historical_holdout")]
    fig = plt.figure(figsize=(14.4,7.55),facecolor="white")
    grid = fig.add_gridspec(2,4,width_ratios=[3.9,1.6,1.6,1.6],left=.11,right=.985,
                            top=.805,bottom=.122,wspace=.22,hspace=.55)
    fig.text(.022,.947,"C2   /   Training horizon and 2 s autonomous forecast error",weight="bold",fontsize=19)
    fig.text(.022,.9,"Raw history  ·  cycle-averaged initial state and targets  ·  three fixed seeds",fontsize=11)
    fig.text(.11,.846,"A     Relative score    /    lower is better",weight="bold",fontsize=12)
    fig.text(.55,.846,"B     Score reduction    /    paired 95% intervals",weight="bold",fontsize=12)
    for i,(values,gains) in enumerate(panels):
        ax = fig.add_subplot(grid[i,0])
        ax.set(xlim=(0,5),ylim=(5,0),yticks=np.arange(5)+.5,yticklabels=NAMES,
               xticks=np.arange(5)+.5,xticklabels=["0.5 s","1 s","1.5 s","2 s","Total drop"])
        ax.tick_params(length=0,pad=6)
        ax.spines[:].set_visible(False)
        text = ["Development   /   27 flights","Historical holdout   /   28 flights"][i]
        ax.text(-.19,1.055,text,transform=ax.transAxes,weight="bold",fontsize=11)
        for y,row in enumerate(values):
            for x,value in enumerate([*row,row[0]-row[-1]]):
                best = x<4 and value==values[:,x].min()
                color = "#175870" if best else ("#eef1f6" if x==4 else
                        plt.cm.GnBu(.06+.30*np.clip((.8-value)/.4,0,1)))
                ax.add_patch(Rectangle((x,y),1,1,fc=color,ec="white",lw=2))
                ax.text(x+.5,y+.5,f"{value:.3f}",ha="center",va="center",color="white" if best else INK,
                        weight="bold" if best or x==4 else "normal",fontsize=11)
        for j,g in enumerate(gains):
            ax = fig.add_subplot(grid[i,j+1])
            limits = pd.concat([p[1][j] for p in panels])
            lo,hi = min(0,limits.lo.min()),max(0,limits.hi.max())
            margin = (hi-lo)*.09
            ax.set(xlim=(lo-margin,hi+margin),ylim=(5,0),yticks=[])
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(length=0,pad=6,labelsize=9)
            ax.spines[:].set_visible(False)
            ax.axvline(0,color="#7990a0",lw=1,ls="--")
            ax.grid(axis="x",color="#dce4eb",lw=.6)
            ax.set_title(["0.5 → 1 s","1 → 1.5 s","1.5 → 2 s"][j],color=COLORS[j],weight="bold",fontsize=11)
            for y,r in enumerate(g.itertuples()):
                ax.axhspan(y,y+1,color="#f4f7fa" if y%2==0 else "white",zorder=-1)
                ax.plot([r.lo,r.hi],[y+.5]*2,"|-",color=COLORS[j],lw=1.7,ms=7)
                ax.plot(r.value,y+.5,"o",color=COLORS[j],ms=4)
                right = r.value < (lo+hi)/2
                ax.annotate(f"{r.value:+.3f}",(r.hi if right else r.lo,y+.5),
                            xytext=(5 if right else -5,0),textcoords="offset points",
                            ha="left" if right else "right",va="center",fontsize=8)
    fig.text(.022,.03,"Dark cells mark the lowest score per column. Total drop = 0.5 s score − 2 s score. "
             "Positive gains favor longer training horizons. Scales vary by interval.",fontsize=10)
    for ext in ("pdf","png"):
        fig.savefig(ROOT/("C2."+ext),dpi=220)


if __name__=="__main__":
    main()
