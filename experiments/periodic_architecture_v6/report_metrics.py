"""Use the frozen bootstrap and preregistration for each separately named evaluation population."""
import numpy as np
import pandas as pd

from scope import V5_RESULTS
from summarize_frozen import compute

VALUES = ["value","lo","hi","seed_17","seed_29","seed_43"]
KEYS = ["family","variant","scope","start","horizon","kind","model","name","train_steps","reference_steps","metric"]


def summarize(result, coverage):
    strata = {"all": sorted(coverage.index[coverage.admitted > 0])}
    strata.update({day: sorted(group.index[group.admitted > 0]) for day, group in coverage.groupby("date")})
    definitions = pd.read_csv(V5_RESULTS / "registered_comparisons.csv")
    primary_index = pd.read_csv(V5_RESULTS / "validation/primary.csv").query("stratum=='all'")[KEYS + ["rq"]]
    if primary_index.duplicated(KEYS).any():
        raise ValueError("duplicate frozen endpoint")
    primary, architecture, ranks = [], [], []
    for family in ("C", "D"):
        dest = result / family
        frame = pd.read_parquet(dest / "flight_mse.parquet")
        if set(frame.flight) != set(strata["all"]):
            raise ValueError("inconsistent flight support for " + family)
        support = pd.read_csv(dest / "support.csv").join(coverage.date, on="flight", validate="many_to_one")
        support.groupby(["date","variant","scope","start","horizon"])[["windows_v","windows_w","points_v","points_w"]].sum().to_csv(dest / "native_support_by_date.csv")
        for day, flights in strata.items():
            if not flights:
                continue
            stats = compute(frame, family, day, flights)
            stats.to_parquet(dest / f"statistics_{day}.parquet", index=False)
            selected = primary_index[primary_index.family == family].merge(stats, on=KEYS, how="left", validate="one_to_one")
            selected["stratum"] = day
            primary.append(selected)
            if family == "C":
                z = stats.query("variant=='moving' and scope=='full' and horizon==0.5 and train_steps==25 and metric=='relative_score'")
                architecture.append(z[z.kind.isin(["architecture_gap","task_architecture_interaction"])])
                models = z[z.kind == "rmse"].copy()
                for col in ["value", *VALUES[3:]]:
                    models["rank_"+col] = models.groupby("name")[col].rank(method="min")
                ranks.append(models)
    primary = pd.concat(primary, ignore_index=True)
    primary.to_csv(result / "primary.csv", index=False)
    dev = pd.read_csv(V5_RESULTS / "validation/primary.csv").query("stratum=='all'")
    primary.merge(dev[KEYS + VALUES], on=KEYS, validate="many_to_one", suffixes=("","_development")).to_csv(result / "paired_with_development.csv", index=False)
    criteria = [c for c in definitions if c not in ("claim","rq","expected_sign")]
    checked = definitions.merge(primary.drop(columns="rq"), on=criteria, validate="one_to_many")
    checked["n_flights"] = checked.stratum.map({day: len(ids) for day, ids in strata.items()})
    signed = checked[["lo","hi",*VALUES[3:]]].multiply(checked.expected_sign, axis=0)
    checked["assessment"] = np.select([checked.n_flights < 2, signed.gt(0).all(axis=1), signed.lt(0).all(axis=1)],
                                      ["insufficient_flights","supported_direction","opposite_direction"], default="inconclusive")
    checked.to_csv(result / "claims.csv", index=False)
    pd.concat(architecture).to_csv(result / "rq1_architecture_pairs.csv", index=False)
    pd.concat(ranks).to_csv(result / "rq1_descriptive_ranks.csv", index=False)
