"""Plot one median ordinary, large and abrupt flight waveform from the shared phase Oracle roster."""
import matplotlib.pyplot as plt
from phase_task import *


def main():
    fit.gpu()
    batch,r,rows=dataset("dev")
    labels,amp,jump=strata(r,batch["y"][:,:26],batch["y"][:,26:])
    archive=np.load(ROOT/"predictions/h1_task_oracles.npz")
    ix=pd.Series(np.arange(len(rows)),index=rows).loc[archive["rows"]].to_numpy()
    display=[]
    for name in ("ordinary","large","abrupt"):
        ids=np.flatnonzero(labels[ix]==name)
        v=(jump if name=="abrupt" else amp)[ix[ids]]
        display.append(ids[np.argsort(v)[len(ids)//2]])
    chosen=ix[display]; devrows=rows[chosen]
    model=original(AB_PHASE,17)
    b=prepare(model,{key:value[chosen] for key,value in batch.items()})
    fit_delta=np.load(ROOT/"predictions/h1_dev17.npz")["C2"][chosen]
    clocks={"Native":b["native"],"C2":b["native"]+torch.as_tensor(fit_delta,device="cuda"),
            "Measured phase":b["measured"],"Smooth Oracle":b["native"]+torch.as_tensor(archive["smooth"][display],device="cuda")}
    curves={k:batches(model,b,v).cpu().numpy() for k,v in clocks.items()}
    fig,axes=plt.subplots(3,2,figsize=(11,7),layout="constrained")
    ms=np.arange(1,51)*20
    for i,panel in enumerate(axes):
        for ax,j in zip(panel,(5,6)):
            ax.plot(ms,batch["y"][chosen[i],26:,j],c="k",lw=1.5,label="Measured motion")
            for name,wave in curves.items():ax.plot(ms,wave[i,:,j],lw=1.1,label=name)
            ax.axvline(200,ls=":",color="grey")
            ax.set(ylabel=f"{labels[chosen[i]]} · {AXES[j]} (rad/s)",xlabel="Lead (ms)")
    axes[0,-1].legend(fontsize=7)
    fig.savefig(ROOT/"figures/h1_waves.png",dpi=140)
    r.iloc[chosen].assign(kind=labels[chosen],archive_row=devrows).to_csv(ROOT/"results/h1_wave_rows.csv",index=False)


if __name__=="__main__": main()
