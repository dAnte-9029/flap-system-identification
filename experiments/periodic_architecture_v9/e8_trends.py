"""Classify the two observed supervision changes and plot paired intervals."""
from e8_stats import OUT,POPS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def main():
    frames=[]
    for pop in POPS:
        d=pd.read_csv(OUT/f"{pop}_paired.csv").query("end==100").copy()
        d["point_pattern"]=np.select([
            (d.change_05_to_1<0)&(d.change_1_to_2<0),
            (d.change_05_to_1>0)&(d.change_1_to_2>0),
            (d.change_05_to_1*d.change_1_to_2<0)],
            ["decreasing","increasing","turn"],default="tied")
        for label,lo,hi in (("first","lo01","hi01"),("second","lo12","hi12")):
            d[label]=np.select([d[hi]<0,d[lo]>0],["decrease","increase"],default="unresolved")
        frames.append(d.assign(population=pop))
        fig,axes=plt.subplots(3,2,figsize=(9,8),layout="constrained")
        for j,model in enumerate(("gru","tcn")):
            for i,(arm,metric) in enumerate((("C1","native_auto_minus_local"),("C2-C3","common_avg_autonomous"),("C1avg-C2","common_avg_autonomous"))):
                ax=axes[i,j]
                for k,a in enumerate(("q","vD")):
                    r=d.query("model==@model and arm==@arm and measure==@metric and estimand=='signed' and axis==@a").iloc[0]
                    y=np.array([r.change_05_to_1,r.change_1_to_2])
                    ax.errorbar(np.arange(2)+.11*(k-.5),y,yerr=[y-[r.lo01,r.lo12],[r.hi01,r.hi12]-y],fmt="o",label=a+" "+("(rad/s)²" if a=="q" else "(m/s)²"))
                ax.axhline(0,color=".5",lw=.8)
                ax.set(title=f"{model.upper()}  {arm} {metric.replace('_',' ')}",xticks=[0,1],xticklabels=["0.5 → 1 s","1 → 2 s"])
                ax.legend(fontsize=8)
        fig.savefig(OUT/f"{pop}_adjacent_contrasts.pdf")
        plt.close(fig)
    pd.concat(frames).to_csv(OUT/"patterns.csv",index=False)
if __name__=="__main__":main()
