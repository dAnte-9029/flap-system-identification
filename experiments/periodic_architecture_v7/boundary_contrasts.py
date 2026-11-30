"""Compare history gains across equally long forecast intervals on identical flights."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from interactions import AXES, METRICS, MODELS, OUT, SEEDS

def read_cells(pop, complete):
    groups = ["original", "supplement"] if complete else ["original"]
    cells = []
    for group in groups:
        file = OUT / pop / group / "flight_mse.parquet"
        scores = pd.read_parquet(file)
        keep = scores.variant.eq("moving") & (
            (scores.scope.eq("full") & scores.horizon.isin([.5, 1.])) |
            (scores.scope.eq("interval") & scores.start.isin([.5, 1.])))
        paths = ["C2", "C3", "slow_hold"] if group == "original" else ["C2", "C3"]
        cells.append(scores[keep & scores.path.isin(paths)])
    return pd.concat(cells, ignore_index=True)

def analyze(pop, complete=True):
    frame = read_cells(pop, complete)
    flights = sorted(frame.flight.unique())
    count = len(flights)
    draws = np.random.default_rng(17).multinomial(count,np.full(count,1/count),2000)
    weights = np.vstack([np.ones(count),draws])/count
    rows = []
    for boundary in (.5,1.):
        # (0,b] and (b,2b] have identical widths and distinct timestamps.
        before = frame[frame.scope.eq("full") & frame.horizon.eq(boundary)]
        after = frame[frame.scope.eq("interval") & frame.start.eq(boundary)]
        assert after.horizon.eq(2*boundary).all()
        def axis_rmse(block):
            ordered = block.set_index("flight").loc[flights, AXES]
            assert len(ordered)==count and ordered.notna().all().all()
            return np.sqrt(weights @ ordered.to_numpy())
        def metrics(axis, hold):
            return np.column_stack([axis, np.linalg.norm(axis[:,:3],axis=1),
                np.linalg.norm(axis[:,3:],axis=1), (axis/hold).mean(axis=1)])
        changes = {}
        for steps in (int(boundary*50),100):
            for model in MODELS:
                if not ((before.model==model)&(before.train_steps==steps)).any():
                    continue
                gains=[]
                for block in (before,after):
                    hold=axis_rmse(block[block.path.eq("slow_hold")])
                    members=block[(block.model==model)&(block.train_steps==steps)]
                    arms={}
                    for path in ("C2","C3"):
                        arms[path]=np.stack([metrics(axis_rmse(members[(members.path==path)&(members.seed==seed)]),hold)
                                             for seed in SEEDS])
                    gains.append(arms["C3"]-arms["C2"])
                changes[model,steps]=gains[1]-gains[0]
                def record(kind,data):
                    estimate=data.mean(axis=0)
                    low,high=np.quantile(estimate[1:],[.025,.975],axis=0)
                    for j,metric in enumerate(METRICS):
                        rows.append(dict(population=pop,model=model,steps=steps,boundary=boundary,
                            metric=metric,contrast=kind,value=estimate[0,j],lo=low[j],hi=high[j],
                            seed17=data[0,0,j],seed29=data[1,0,j],seed43=data[2,0,j],flights=count))
                record("earlier_history_gain",gains[0])
                record("later_history_gain",gains[1])
                record("later_minus_earlier",changes[model,steps])
                short=(model,int(boundary*50))
                if steps==100 and short in changes:
                    record("covered_minus_extrapolated_change",changes[model,steps]-changes[short])
    return pd.DataFrame(rows)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("population",choices=["development","historical_holdout"])
    parser.add_argument("--original-only",action="store_true")
    args=parser.parse_args()
    result=analyze(args.population,not args.original_only)
    label="original" if args.original_only else "complete"
    result.to_csv(OUT/args.population/f"boundary_contrasts_{label}.csv",index=False)
