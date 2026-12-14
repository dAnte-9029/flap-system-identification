"""V10 flight bootstrap, fixed full 2 s forecast. All contrasts share draws."""
import sys
import itertools
import json
import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"periodic_architecture_v7"))
from interactions import AXES, METRICS, MODELS, SEEDS, PATHS

STEPS = [25,50,75,100]
FIELDS = ["value","lo","hi","seed17","seed29","seed43"]
KEY = ["model","path","steps","metric"]
RESULT = HERE/"results"
ARCHIVE = HERE/"local/v10"


def samples(data,steps):
    flights = sorted(data.flight.unique())
    n = len(flights)
    weights = np.vstack([np.ones(n),np.random.default_rng(17).multinomial(n,np.full(n,1/n),2000)])/n
    def roots(group):
        group = group.set_index("flight").sort_index()
        assert group.index.tolist()==flights
        return np.sqrt(weights @ group[AXES].to_numpy())
    holds = {p:roots(g) for p,g in data.query("model=='persistence'").groupby("path")}
    scores = {}
    for key,group in data.query("model!='persistence'").groupby(["model","path","train_steps"]):
        axes = np.stack([roots(group[group.seed==s]) for s in SEEDS])
        b = holds["raw_hold" if key[1]=="C1_raw" else "slow_hold"]
        scores[key] = np.concatenate((axes,np.linalg.norm(axes[:,:,:3],axis=2,keepdims=True),
            np.linalg.norm(axes[:,:,3:],axis=2,keepdims=True),(axes/b).mean(axis=2,keepdims=True)),axis=2)
    assert set(scores)==set(itertools.product(MODELS,PATHS,steps))
    return scores


def summarize(scores):
    rows = []
    def add(kind,m,p,k,x,prev=0):
        mean = x.mean(axis=0)
        lo,hi = np.quantile(mean[1:],[.025,.975],axis=0)
        for j,metric in enumerate(METRICS):
            rows.append((kind,m,p,k,prev,metric,mean[0,j],lo[j],hi[j],*x[:,0,j]))
    for (m,p,k),x in scores.items():
        add("performance",m,p,k,x)
    if ("mlp","C2",75) in scores:
        for m,p in itertools.product(MODELS,PATHS):
            for k in STEPS[1:]:
                add("gain",m,p,k,scores[m,p,k-25]-scores[m,p,k],k-25)
            a,b,c = [scores[m,p,k] for k in STEPS[1:]]
            add("middle_minus_last_gain",m,p,100,(a-b)-(b-c),50)
            add("total_gain",m,p,100,scores[m,p,25]-c,25)
        gap = {k:scores["transformer","C2",k]-scores["tcn","C2",k] for k in STEPS}
        for k in STEPS:
            add("transformer_minus_tcn","transformer","C2",k,gap[k])
            if k>25:
                add("gap_reduction","transformer","C2",k,gap[k-25]-gap[k],k-25)
        add("middle_minus_last_gap_reduction","transformer","C2",100,
            (gap[50]-gap[75])-(gap[75]-gap[100]),50)
    stats = pd.DataFrame(rows,columns=["kind","model","path","steps","previous_steps","metric",*FIELDS])
    assert np.isfinite(stats[FIELDS]).all().all()
    perf = stats.query("kind=='performance'").copy()
    perf["rank"] = perf.groupby(["path","steps","metric"]).value.rank(method="min").astype(int)
    return perf, stats.query("kind!='performance'")


def verify(perf,root):
    ref = pd.read_csv(root/"performance_and_ranks.csv").query("scope=='full' and horizon==2").set_index(KEY)
    assert len(ref)==540
    new = perf.set_index(KEY).loc[ref.index]
    err = (new[FIELDS]-ref[FIELDS]).abs().to_numpy().max()
    assert err<1e-10 and (new["rank"]==ref["rank"]).all()
    return err


def inherited(root):
    return pd.read_parquet(root/"flight_seed_axis_mse.parquet").query("scope=='full' and horizon==2")


def publish(pop):
    dest,root = RESULT/pop,ARCHIVE/pop
    old = inherited(root)
    new = pd.read_parquet(dest/"flight_mse.parquet")
    def baseline(df):
        return df.query("model=='persistence'").set_index(["flight","path"])[AXES].sort_index()
    pd.testing.assert_frame_equal(baseline(old),baseline(new),atol=1e-10,rtol=1e-8)
    data = pd.concat([old,new.query("model!='persistence'")],ignore_index=True)
    assert (data.variant=="moving").all() and (data.start==0).all()
    assert not data.duplicated(["flight","path","model","seed","train_steps"]).any()
    expected = set(pd.read_csv(RESULT/"matrix_180.csv").id)
    actual = {f"{r.model}_{r.path[:2]}_{r.seed}_n{r.train_steps}" for r in data.itertuples() if r.model!="persistence"}
    assert actual == expected and len(expected)==180
    perf,contrasts = summarize(samples(data,STEPS))
    if pop=="development" and (HERE/"local/c2.csv").exists():
        early = pd.read_csv(HERE/"local/c2.csv",index_col=0).iloc[:,0]
        final = perf.query("path=='C2' and steps==75 and metric=='relative_score'").set_index("model").value
        np.testing.assert_allclose(final.loc[early.index],early,atol=1e-12,rtol=0)
    err = verify(perf,root)
    data.to_parquet(dest/"flight_seed_axis_mse.parquet",index=False)
    perf.to_csv(dest/"performance_and_ranks.csv",index=False)
    contrasts.to_csv(dest/"paired_contrasts.csv",index=False)
    checks = dict(members=len(actual),v10_rows=540,max_absolute_difference=err,
                  persistence_max_abs=float((baseline(old)-baseline(new)).abs().to_numpy().max()))
    (dest/"checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(pop,checks)
    print(perf.query("metric=='relative_score' and path=='C2'").pivot(index="model",columns="steps",values="value"))


if __name__=="__main__":
    publish(sys.argv[1])
