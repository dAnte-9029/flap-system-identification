"""Equal-flight/date physical scores and phase sensitivity by condition."""
import matplotlib.pyplot as plt
from phase_task import *

SLICES={"20–100":(1,5),"120–200":(6,10),"20–200":(1,10),"220–500":(11,25),
        "520–1000":(26,50),"1000":(50,50),"wave":(1,50)}


def pool(data):
    output=[]
    keys=["name","seed","fold","date","flight","variant"]
    for horizon,(lo,hi) in SLICES.items():
        g=data[data.lead.between(lo,hi)].groupby(keys)
        scores=g[list(AXES)].mean()
        scores["v_vec"]=scores.loc[:,AXES[2:5]].sum(1)
        scores["w_vec"]=scores.loc[:,AXES[5:]].sum(1)
        scores=np.sqrt(scores)
        for metric in ("phase_mae","abs_correction","hz_change","nonpositive_hz"):
            scores[metric]=g[metric].mean()
        scores["horizon"]=horizon
        output.append(scores.reset_index())
    flight=pd.concat(output)
    day=flight.drop(columns="flight").groupby(["name","seed","fold","date","variant","horizon"]).mean().reset_index()
    return day


def main():
    df=pd.concat([pd.read_parquet(ROOT/"results/h1_interventions.parquet"),pd.read_parquet(ROOT/"results/h1_calibration.parquet")])
    day=pool(df)
    day.to_csv(ROOT/"results/h1_dates.csv.gz",index=False)
    summary=day.groupby(["name","variant","horizon"])[[*AXES,"w_vec","v_vec","phase_mae","abs_correction","hz_change","nonpositive_hz"]].mean()
    summary.to_csv(ROOT/"results/h1_summary.csv")
    case=pd.read_parquet(ROOT/"results/h1_jacobian.parquet")
    condition=[]
    keys=["model","kind","axis"]
    for hr,(lo,hi) in SLICES.items():
        s=case[case.lead.between(lo,hi)].copy()
        for v in ("current_j2","past_j2","phase_rad"): s[v]*=s.n
        a=s.groupby(keys)[["n","current_j2","past_j2","response_dot","response_sse","residual_sse","phase_rad","weighted_phase_rad","j2_sum"]].sum()
        a["current_rms"]=np.sqrt(a.current_j2/a.n)
        a["past_norm"]=np.sqrt(a.past_j2/a.n)
        a["current_share"]=a.current_j2/(a.current_j2+a.past_j2)
        a["signed_cosine"]=a.response_dot/np.sqrt(a.response_sse*a.residual_sse)
        a["plain_mae"]=a.phase_rad/a.n
        a["sensitivity_weighted_mae"]=a.weighted_phase_rad/a.j2_sum
        a["linear_skill"]=(2*a.response_dot-a.response_sse)/a.residual_sse
        a["horizon"]=hr
        condition.append(a.reset_index())
    pd.concat(condition).to_csv(ROOT/"results/h1_conditions.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(11,3.5),layout="constrained")
    line=df.query("name=='dev'").copy()
    line["angular"]=np.sqrt(line[list(AXES[5:])].sum(1))
    line["p"]=np.sqrt(line.p)
    agg=line.groupby(["variant","seed","date","lead"])[["angular","p","phase_mae"]].mean().groupby(["variant","lead"]).mean()
    for ax,metric in zip(axes,["phase_mae","p","angular"]):
        for v in ["C0","C1","C2","C3"]:
            a=agg.loc[v,metric]
            ax.plot(a.index*20,a,label=v)
        ax.set(xlabel="Lead (ms)",ylabel={"phase_mae":"Phase MAE (rad)","p":"p RMSE (rad/s)","angular":"Angular RMSE (rad/s)"}[metric])
    axes[0].legend()
    fig.savefig(ROOT/"figures/h1_frozen_clock.png",dpi=140)


if __name__=="__main__": main()
