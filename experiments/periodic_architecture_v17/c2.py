"""Evaluate C2 development as soon as all its members finish. Reuse trajectories in replay."""
import itertools
from freeze import ARCHIVE, OUT, HERE, RESULT, MODELS, SEEDS, selected, extract, pd, np
from score import trajectory
import replay


def main():
    pop = "development"
    old = pd.read_csv(extract("matrix_135.csv")).set_index("id")
    norms = pd.read_csv(HERE.parent/"periodic_architecture_v5/results/frozen_models.csv").set_index("id")
    rows = pd.DataFrame([selected("C2",m,s,old,norms) for m,s in itertools.product(MODELS,SEEDS)])
    native,ids,_ = replay.projection(pop)
    (RESULT/pop).mkdir(parents=True,exist_ok=True)
    folder = replay.infer(pop,native,rows)
    paths = np.stack([np.load(folder/(name+".npy")) for name in rows.id],axis=2)
    mse = np.empty((len(ids),len(rows),6))
    for trace,group in ids.groupby("trace"):
        with np.load(native/f"{trace}.npz") as z:
            for j,ch in enumerate("vw"):
                clock,truth = z["t"+ch],z["avg"+ch]
                for r in group.itertuples():
                    dec = r.decision_us*1e-6
                    lo,hi = clock.searchsorted([dec,dec+2],"right")
                    pos = ((clock[lo:hi]-dec)*50).clip(0,100)
                    y = trajectory(paths,r.Index,j,pos)
                    mse[r.Index,:,3*j:3*j+3] = ((y-truth[lo:hi,None])**2).mean(0)
    flights = np.stack([mse[g.index].mean(0) for _,g in ids.groupby("flight")])
    ref = pd.read_parquet(ARCHIVE/pop/"flight_seed_axis_mse.parquet")
    axes = ["vN","vE","vD","p","q","r"]
    hold = ref.query("scope=='full' and horizon==2 and path=='slow_hold'").sort_values("flight")
    assert hold.flight.tolist()==sorted(ids.flight.unique())
    score = np.sqrt(flights.mean(0)/hold[axes].mean().to_numpy()).mean(1)
    series = pd.Series(score,index=rows.architecture).groupby(level=0).mean().sort_values()
    series.to_csv(OUT/"c2.csv")
    print(series)


if __name__=="__main__":
    main()
