"""Run from the worktree root with the repository interpreter."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import use

use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from records import flights, audit_records
from study import (prepare, windows, coverage, replay, report, outcomes, truth,
                   fit, run, HISTORY, BANK, TH, V, W, R, N, E, ALT, H, DT)
from task import sweep, DISTANCES, MIN_DATES


def draw(ans, df, pairs):
    regular = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    bold = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    ink = "#172e46"
    muted = "#465f75"
    green = "#13776c"
    colors = ["#e9eff3","#ffda93",green]
    fig = plt.figure(figsize=(11,6.6), facecolor="white")
    def label(x,y,text,size=11,color=ink,strong=False,**kwargs):
        fig.text(x,y,text,color=color,fontproperties=bold if strong else regular,
                 fontsize=size,**kwargs)
    label(.05,.92,"换线指令的实飞覆盖在哪里中断？",19,strong=True)
    label(.05,.865,"任务模式  ·  同一实测初态附近有 8 天、38 架次记录。格内为能匹配到目标截面的日期数，共 8 天。",11,muted)
    grid = fig.add_axes([.18,.542,.772,.26])
    keys = [(1,"hold"),(-1,"fast"),(-1,"early"),(1,"fast"),(1,"early")]
    values = ans.pivot(index=["side","choice"],columns="D",values="dates").loc[keys].values
    grid.imshow(np.minimum(values,MIN_DATES),aspect="auto",cmap=ListedColormap(colors),
                vmin=0,vmax=MIN_DATES,interpolation="nearest")
    for (i,j),v in np.ndenumerate(values):
        grid.text(j,i,str(v),ha="center",va="center",fontsize=11,
                  color="white" if v>=MIN_DATES else (ink if v else "#7a8c9a"))
    grid.set_yticks(range(5),["保持 · 左右共用","左移 · 快转","左移 · 提早减弱","右移 · 快转","右移 · 提早减弱"],
                    fontproperties=regular,fontsize=11)
    grid.set_xticks(np.arange(len(DISTANCES)),DISTANCES)
    grid.set_xticks(np.arange(len(DISTANCES)+1)-.5,minor=True)
    grid.set_yticks(np.arange(6)-.5,minor=True)
    grid.grid(which="minor",color="white",linewidth=2)
    grid.axhline(2.5,color="white",lw=4)
    grid.tick_params(which="both",length=0,pad=6,colors=ink)
    grid.spines[:].set_visible(False)
    label(.18,.45,"公布任务时剩余前向距离（米）",10,muted)
    grid.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,["无匹配","仅 1 天","至少 2 天"])],
                loc="upper right",bbox_to_anchor=(1,-.21),ncol=3,frameon=False,prop=regular)
    label(.05,.37,"实飞中能配对的低转向与高转向片段",13,strong=True)
    label(.95,.37,"两种模式合计  ·  73 对",11,muted,ha="right")
    chart = fig.add_axes([.11,.15,.84,.161])
    counts = df.loc[np.asarray(pairs)[:,0]].groupby(["date","mode"]).size().unstack(fill_value=0)
    pos = np.arange(len(counts))
    chart.bar(pos,counts[3],width=.53,color="#335c85",label="任务模式")
    chart.bar(pos,counts[15],width=.53,bottom=counts[3],color="#8ab8da",label="稳定模式")
    for i,h in enumerate(counts.sum(1)):
        chart.text(i,h+.4,str(h),ha="center",fontsize=10,color=ink)
    chart.set_xticks(pos,[s[-5:].replace("-","/") for s in counts.index])
    chart.set_ylim(0,22)
    chart.set_yticks([0,10,20])
    chart.set_axisbelow(True)
    chart.grid(axis="y",color="#e2e8ed")
    chart.tick_params(length=0,colors=muted,pad=6)
    chart.spines[:].set_visible(False)
    chart.legend(loc="upper right",prop=regular,frameon=False,bbox_to_anchor=(1.04,1.18))
    label(.05,.035,"上图按初态和三路参考的时间序列匹配。下图只要求同日、同模式，初态和平均纵向参考接近。配对数不代表独立架次。",10,muted)
    fig.savefig(Path(__file__).with_name("coverage.png"),dpi=175)
    plt.close(fig)


def audit_minimum(records,df,tapes,errors):
    native = {name:tas for _,name,_,_,tas in records}
    minima = []
    for rec in df.itertuples():
        ts,v,src = native[rec.flight]
        i,j = ts.searchsorted([rec.us, rec.us+int(H*DT*1e6)+1])
        valid = (src[i:j]==1) & (v[i:j]>0) & (v[i:j]<=30)
        assert valid.any()
        minima.append(v[i:j][valid].min())
    delta = outcomes(truth(tapes))[:,2]-minima
    raw = errors[:,:,2] + delta[:,None]
    z = pd.DataFrame(dict(smoothing=delta, M0=raw[:,0], M1=raw[:,1],
                          mae0=abs(raw[:,0]),mae1=abs(raw[:,1])))
    by_day = z.groupby([df["class"],df.date,df.flight]).mean().groupby(level=[0,1]).mean()
    print("Native TAS sensitivity, same predictions against unaveraged sensor minima")
    print(by_day.groupby(level=0).mean().round(5))


def check_rollout(blocks,tapes):
    model = fit(blocks)
    hist = tapes[:10,:HISTORY+1]
    ref = tapes[:10,HISTORY:-1,BANK:TH+1]
    altered = ref.copy()
    altered[:,:,0] = 0
    for j in (0,1):
        original = run(model,hist,ref,j)
        changed = run(model,hist,altered,j)
        # Bank inputs first take effect after one common step.
        np.testing.assert_allclose(original[:,1,:BANK],changed[:,1,:BANK])
        assert not np.allclose(original[:,:,R],changed[:,:,R])
        same = np.allclose(original[:,:,V:W+1],changed[:,:,V:W+1])
        assert same == (j==0)
        np.testing.assert_allclose(original[:,0,N:ALT+1],0)
        suffix = ref.copy()
        suffix[:,10:,:] = 0
        np.testing.assert_allclose(original[:,:12,:BANK],run(model,hist,suffix,j)[:,:12,:BANK])
    print("Checked delayed reference timing and longitudinal isolation")


def main():
    pd.set_option("display.width",180)
    pd.set_option("display.max_columns",20)
    records = list(flights())
    audit_records(records)
    blocks = prepare(records)
    df,tapes = windows(blocks)
    pairs = coverage(df)
    errors = replay(blocks,df,tapes)
    report(df,errors)
    audit_minimum(records,df,tapes,errors)
    check_rollout(blocks,tapes)
    print("Matched subset")
    report(df.loc[np.array(pairs).ravel()],errors)
    ans = sweep(blocks,df,tapes)
    draw(ans,df,pairs)


if __name__ == "__main__":
    main()
