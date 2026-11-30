"""Report tables and figure for the fixed Phase IV endpoints."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from phase4 import *

def table(headers,rows):
    return "\n".join("| "+" | ".join(map(str,row))+" |" for row in [headers,["---"]*len(headers),*rows])

def ci(row):
    return f"{row.value:+.4f} [{row.lo:+.4f}, {row.hi:+.4f}]"

def main():
    final=json.loads((OUT/"training_done.json").read_text())["plateau_epoch"]
    selections=[("最佳",OUT/f"E_best_{final}"),("第144轮末次",OUT/"E_last144_144")]
    if final!=144:selections.append(("144轮内最佳",OUT/"E_best_144"))
    parts=["# Phase IV 配对统计", "收益等于零通道 D1 的 RMSE 减残余通道 D2 的 RMSE，正数代表提供残余后更准确。下列区间为 95% 整架次配对百分位区间。"]
    for label,path in selections:
        p=pd.read_csv(path/"primary_vD.csv")
        rows=[]
        for r in p[p.kind.isin(["paired_gain","horizon_interaction","architecture_difference","three_way_interaction"])].itertuples():
            rows.append([r.model,r.kind,r.train_steps*.02,r.reference_steps*.02 if r.reference_steps else "",ci(r),
                         f"{r.seed_17:+.4f}",f"{r.seed_29:+.4f}",f"{r.seed_43:+.4f}"])
        parts.extend([f"## {label}，2 s 全窗慢 vD",
          table(["架构","比较","训练时域 s","差分参照 s","均值 [区间]","17","29","43"],rows)])
        a=pd.read_parquet(path/"statistics.parquet")
        absolute=a.query("kind=='rmse' and variant=='moving'")
        metrics=["vN","vE","vD","p","q","r","velocity","rate","relative_score"]
        wide=absolute.pivot(index=["scope","start","horizon","model","name","train_steps"],
                            columns="metric",values="value")[metrics]
        wide.to_csv(path/"absolute_rmse.csv")
        full=wide.reset_index().query("scope=='full' and horizon==2")
        rows=[[r["model"],r["name"],r["train_steps"]*.02,*[f"{r[k]:.4f}" for k in metrics]] for _,r in full.iterrows()]
        parts.extend([f"### {label}，2 s 全窗绝对误差与持续值",
                      table(["架构","路径","训练时域 s",*metrics],rows)])
        b=a.query("kind=='paired_gain' and variant=='moving'")
        for scope in ("full","interval","endpoint"):
            rows=[]
            for (model,metric,n),g in b[b.scope==scope].groupby(["model","metric","train_steps"]):
                rows.append([model,metric,n*.02,*[ci(r) for r in g.sort_values("horizon").itertuples()]])
            suf=["0–0.2","0.2–0.5","0.5–1","1–2"] if scope=="interval" else ["0.2","0.5","1","2"]
            parts.extend([f"### {label}，{dict(full='全窗',interval='互斥区间',endpoint='端点')[scope]}",
                table(["架构","指标","训练时域 s",*suf],rows)])
    rows=[]
    for label,path in [("最佳",V3/"results/C_144"),("第144轮末次",OUT/"C_last144_144")]:
        p=pd.read_csv(path/"primary_vD.csv")
        for r in p.query("kind in ['paired_gain','three_way_interaction']").itertuples():
            rows.append([label,r.model,r.name,r.train_steps*.02,r.reference_steps*.02 if r.reference_steps else "",ci(r)])
    parts.extend(["## Phase III-C 两种权重规则，2 s 全窗慢 vD",table(["权重","架构","收益","训练时域 s","差分参照 s","均值 [区间]"],rows)])
    (HERE/"tables_zh.md").write_text("\n\n".join(parts)+"\n")
    # Best and last are paired within seed, with identical series of flight draws.
    fig,ax=plt.subplots(1,2,figsize=(9.0,3.8),constrained_layout=True)
    for ix,(metric,unit) in enumerate([("vD","m/s"),("rate","rad/s")]):
        for mode_index,(label,path) in enumerate(selections[:2]):
            a=pd.read_parquet(path/"statistics.parquet")
            f=a.query("kind=='paired_gain' and variant=='moving' and scope=='full' and horizon==2 and metric==@metric")
            for j,(model,color) in enumerate([("gru","#08756b"),("tcn","#b55331")]):
                g=f[f.model==model].sort_values("train_steps")
                x=np.array([0,1])+(j-.5)*.20+(mode_index-.5)*.065
                y=g.value.to_numpy()
                ax[ix].errorbar(x,y,yerr=np.array([y-g.lo,g.hi-y]),color=color,marker="o",capsize=3,ms=5,
                    markerfacecolor=color if mode_index==0 else "white",linestyle="-" if mode_index==0 else "--",
                    label=model.upper()+(" best" if mode_index==0 else " last"))
        ax[ix].axhline(0,color="#666",linewidth=.8)
        ax[ix].set_xticks([0,1],["0.5","2"])
        ax[ix].set(xlabel="Training horizon (s)",ylabel=f"RMSE reduction ({unit})",
                   title=["2 s average vertical velocity","2 s average angular-rate vector"][ix])
        ax[ix].spines[["top","right"]].set_visible(False)
        ax[ix].grid(axis="y",alpha=.25)
    ax[1].legend(frameon=False,fontsize=8,ncol=2)
    fig.savefig(OUT/"residual_gain.png",dpi=180)
    plt.close(fig)

if __name__=="__main__":main()
