"""P offset daily decomposition on a common percentage-point axis."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import numpy as np
import pandas as pd
from e43_run import OUT


def main():
    font = font_manager.FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    frames = [pd.read_csv(OUT / (name+".csv")).query("stream=='offset'")
              for name in ("daily","summary")]
    rows = pd.concat(frames,ignore_index=True)
    ink,old,extra,loss = "#17324a","#007e75","#648eed","#c65c36"
    fig,axes = plt.subplots(1,2,figsize=(12,6))
    fig.subplots_adjust(left=.08,right=.97,top=.77,bottom=.17,wspace=.17)
    def label(x,y,s,size,color=ink):
        fig.text(x,y,s,fontproperties=font,fontsize=size,color=color)
    label(.035,.92,"E43    |    P offset 逐日救回与破坏",18)
    label(.035,.853,"■  破坏原成功（向左）",11,loss)
    label(.26,.853,"■  救回旧库有解",11,old)
    label(.455,.853,"■  救回旧库无解",11,extra)
    label(.66,.853,"◆  净补救 G（只计旧库救回减破坏）",11)
    for ax,p,title in zip(axes,"LF",["L   仅检查收平","F   收平后更新航向与滚转"]):
        y = np.arange(len(rows))
        ax.axhspan(6.5,7.5,color="#e9f0f5")
        ax.axvline(0,color=ink,lw=.8)
        gain = rows[p+"_C_old"]*100
        ax.barh(y,-100*rows[p+"_L_loss"],.5,color=loss)
        ax.barh(y,gain,.5,color=old)
        ax.barh(y,100*rows[p+"_C_new"],.5,left=gain,color=extra)
        ax.scatter(rows[p+"_G"]*100,y,s=41,marker="D",color=ink,
                   edgecolor="white",linewidth=.8,zorder=4)
        ax.set_title(title,fontproperties=font,fontsize=13,color=ink)
        ax.set_yticks(y,["6 日","11 日","12 日","13 日","15 日","16 日","18 日","全体"],
                      fontproperties=font)
        ax.set(xlim=(-8.3,4.5),ylim=(7.5,-.5))
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#dbe3ea")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=ink,pad=6)
    label(.035,.047,"单位为百分点，分母含全部任务。11 日仅 1 个起点，全体仍按七日等权。右侧两色之和为全部救回。",11)
    fig.savefig(OUT/"rescue.png",dpi=180)


if __name__=="__main__":
    main()
