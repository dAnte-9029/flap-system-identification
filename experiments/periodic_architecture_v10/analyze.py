"""Phase VII estimators with paired adjacent-horizon and configuration contrasts."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V7 = HERE.parent / "periodic_architecture_v7"
sys.path.insert(0, str(V7))
from interactions import AXES, METRICS, MODELS, PATHS, SEEDS
from paper_results import latex_table

OUT = HERE / "results"
SCOPES = ("full", "interval", "endpoint", "growth")
KEY = ["flight", "scope", "start", "horizon", "path"]


def collect(pop):
    frames = []
    for folder in (V7/"results"/pop/"original", V7/"results"/pop/"supplement", OUT/pop/"supplement"):
        data = pd.read_parquet(folder/"flight_mse.parquet").query("variant=='moving' and scope in @SCOPES")
        holds = data.query("model=='persistence'").set_index(KEY)[AXES].sort_index()
        if not frames:
            baseline = holds
            frames.append(data)
        else:
            pd.testing.assert_frame_equal(baseline, holds, atol=1e-10, rtol=1e-8)
            frames.append(data.query("model!='persistence'"))
    data = pd.concat(frames, ignore_index=True)
    assert not data.duplicated(KEY+["model","train_steps","seed"]).any()
    return data


def summarize(frame):
    records = []
    for (scope, start, horizon), part in frame.groupby(["scope","start","horizon"]):
        flights = sorted(part.flight.unique())
        n = len(flights)
        weights = np.vstack([np.ones(n), np.random.default_rng(17).multinomial(n,np.full(n,1/n),2000)])/n
        def roots(group):
            group = group.set_index("flight").sort_index()
            assert group.index.tolist() == flights
            return np.sqrt(weights @ group[AXES].to_numpy())
        def record(kind, model, path, steps, samples, reference="", prev=0):
            mean = samples.mean(axis=0)
            lo, hi = np.quantile(mean[1:], [.025,.975], axis=0)
            for j, metric in enumerate(METRICS):
                records.append((scope,start,horizon,kind,model,path,steps,reference,prev,metric,
                                mean[0,j],lo[j],hi[j],*samples[:,0,j]))
        holds = {p:roots(g) for p,g in part.query("model=='persistence'").groupby("path")}
        scores = {}
        for (m,p,k),g in part.query("model!='persistence'").groupby(["model","path","train_steps"]):
            axes = np.stack([roots(g[g.seed==s]) for s in SEEDS])
            b = holds["raw_hold" if p=="C1_raw" else "slow_hold"]
            scores[m,p,k] = np.concatenate((axes, np.linalg.norm(axes[:,:,:3],axis=2,keepdims=True),
                np.linalg.norm(axes[:,:,3:],axis=2,keepdims=True),(axes/b).mean(axis=2,keepdims=True)),axis=2)
            record("performance",m,p,k,scores[m,p,k])
        assert len(scores)==60
        for m in MODELS:
            for p in PATHS:
                a,b,c = (scores[m,p,k] for k in (25,50,100))
                record("gain",m,p,50,a-b,p,25)
                record("gain",m,p,100,b-c,p,50)
                record("early_minus_late_gain",m,p,100,(a-b)-(b-c),p,25)
            for p,q in (("C1_avg","C2"),("C2","C3")):
                prev = None
                for k in (25,50,100):
                    diff = scores[m,p,k]-scores[m,q,k]
                    record("configuration_gap",m,p,k,diff,q)
                    if prev is not None:
                        record("gap_change",m,p,k,diff-prev,q,k//2)
                    prev = diff
        if scope=="full":
            for m,other in combinations(MODELS,2):
                for p in PATHS:
                    for k in (25,50,100):
                        record("architecture_gap",m,p,k,scores[m,p,k]-scores[other,p,k],other)
    return pd.DataFrame(records,columns=["scope","start","horizon","kind","model","path","steps",
        "reference","previous_steps","metric","value","lo","hi","seed17","seed29","seed43"])


def publish(pop):
    dest = OUT/pop
    stats = summarize(collect(pop))
    assert np.isfinite(stats[["value","lo","hi","seed17","seed29","seed43"]]).all().all()
    stats.to_parquet(dest/"paired_statistics.parquet",index=False)
    perf = stats.query("kind=='performance' and scope=='full'").copy()
    keys = ["model","path","steps","horizon","metric"]
    old = pd.read_parquet(V7/"results"/pop/"statistics_all.parquet").query("kind=='rmse' and model!='persistence' and scope=='full'").set_index(keys)
    fields = ["value","lo","hi","seed17","seed29","seed43"]
    delta = (perf.set_index(keys).loc[old.index, fields]-old[fields]).abs().max().max()
    assert delta<1e-10 and len(old)==(108//3+36//3)*4*9
    (dest/"inherited_metric_check.txt").write_text(f"{len(old)} historical rows, six fields, maximum absolute difference {delta:.3g}\n")
    perf["rank"] = perf.groupby(["path","steps","horizon","metric"]).value.rank(method="min").astype(int)
    perf.to_csv(dest/"performance_and_ranks.csv",index=False)
    perf.query("horizon==steps/50").to_csv(dest/"own_horizon.csv",index=False)
    stats.query("kind in ['gain','early_minus_late_gain','configuration_gap','gap_change'] and scope=='full'").to_csv(dest/"paired_contrasts.csv",index=False)
    directory = HERE/"paper"/pop
    directory.mkdir(parents=True,exist_ok=True)
    for metric in METRICS:
        rows = []
        for k in (25,50,100):
            for m in MODELS:
                tab=perf.query("steps==@k and model==@m and metric==@metric and horizon==2").set_index("path")
                rows.append([f"{k/50:g}",m.upper(),*[f"{tab.loc[p,'value']:.4f} ({tab.loc[p,'rank']})" for p in PATHS]])
        latex_table(directory/f"{metric}.tex",f"{pop.replace('_',' ').title()}, fixed 2 s forecast. {metric.replace('_',' ')} with within-column architecture rank.",
                    ["Train (s)","Architecture","C1 RAW",r"C1 $\to$ AVG","C2","C3"],rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for metric in ("relative_score","velocity","rate"):
        for kind,paths in (("performance",PATHS),("configuration_gap",["C1_avg","C2"])):
            fig,axs=plt.subplots(1,len(paths),figsize=(3.1*len(paths),3.25),layout="constrained",squeeze=False)
            for ax,p in zip(axs.flat,paths):
                for m in MODELS:
                    g=stats.query("scope=='full' and horizon==2 and kind==@kind and path==@p and model==@m and metric==@metric").sort_values("steps")
                    line,=ax.plot(g.steps/50,g.value,".-",label=m.upper())
                    ax.fill_between(g.steps/50,g.lo,g.hi,alpha=.11,color=line.get_color())
                title=p.replace("C1_avg","C1 → AVG").replace("C1_raw","C1 RAW")
                if kind=="configuration_gap":
                    title += " minus "+("C2" if p=="C1_avg" else "C3")
                    ax.axhline(0,c="gray",lw=.6)
                ax.set(title=title,xlabel="Training horizon (s)",xticks=[.5,1,2])
            axs.flat[0].set_ylabel({"relative_score":"Persistence-normalized score","velocity":"Velocity RMSE (m/s)","rate":"Angular-rate RMSE (rad/s)"}[metric])
            axs.flat[-1].legend(fontsize=6)
            fig.savefig(directory/f"{kind}_{metric}.pdf")
            plt.close(fig)

if __name__=="__main__":
    publish(sys.argv[1])
