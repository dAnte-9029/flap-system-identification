import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from protocol import *

def main():
    labels=["MLP","GRU","LSTM","TCN","Transformer"]
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for i,(metric,h,title,unit) in enumerate([("rate",.5,"Slow angular velocity · 0–0.5 s","rad/s"),("vD",2.,"Slow vertical velocity · 0–2 s","m/s"),("relative_score",2.,"Six-axis relative score · 0–2 s","dimensionless")]):
        ax=axes[i]
        for off,stage,color in [(-.16,"I","#888888"),(0,"A24","#C68631"),(.16,"A","#146F9E")]:
            g=pd.read_csv(OUT/stage/"primary.csv")
            g=g[(g.metric==metric)&(g.horizon==h)].set_index("first").loc[MODELS]
            ax.errorbar(g.value,np.arange(5)+off,xerr=np.array([g.value-g.lo,g.hi-g.value]),label={"I":"Phase I","A24":"Phase II epoch 24","A":"Phase II plateau"}[stage],fmt="o",ms=4,color=color,capsize=2)
        ax.set_title(title);ax.axvline(0,lw=.7,color="black");ax.set_yticks(np.arange(5),labels);ax.invert_yaxis();ax.set_xlabel("RAW → AVG minus direct AVG ("+unit+")")
    axes[0].legend(fontsize=8);fig.savefig(OUT/"A_stability.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,7),layout="constrained")
    contrasts=pd.read_parquet(OUT/"B/paired.parquet")
    for j,(ax,axis) in enumerate(zip(axes.flat,AXES)):
        g=contrasts[(contrasts.metric==axis)&(contrasts.kind=="RAW_history_gain")&(contrasts.scope=="full")]
        for model,label in zip(MODELS,labels):
            r=g[g["first"]==model].sort_values("horizon")
            line=ax.plot(r.horizon,r.value,marker=".",label=label)[0]
            ax.fill_between(r.horizon,r.lo,r.hi,color=line.get_color(),alpha=.09)
        ax.axhline(0,lw=.65,color="black");ax.set_title(axis);ax.set_xticks(HORIZONS);ax.set_xlabel("prediction horizon (s)");ax.set_ylabel("B2 minus B1 RMSE ("+("m/s" if j<3 else "rad/s")+")")
    axes[0,0].legend(fontsize=8);fig.savefig(OUT/"B_history_by_axis.png",dpi=160);plt.close(fig)
    curves=pd.read_parquet(OUT/"curves.parquet")
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout="constrained")
    for ax,arm in zip(axes,["RAW","AVG","B1"]):
        for m,l in zip(MODELS,labels):
            data=curves.query("arm==@arm and model==@m").groupby("epoch").validation.agg(["min","median","max"])
            line=ax.plot(data.index,data["median"],label=l)[0]
            ax.fill_between(data.index,data["min"],data["max"],color=line.get_color(),alpha=.12)
        ax.set_title(arm);ax.set_yscale("log");ax.set_xlabel("epoch");ax.set_ylabel("flight-equal validation loss")
    axes[0].legend(fontsize=8);fig.savefig(OUT/"validation_plateau.png",dpi=160);plt.close(fig)
if __name__=="__main__":main()
