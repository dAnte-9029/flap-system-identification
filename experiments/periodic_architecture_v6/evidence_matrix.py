"""Populate only completed, named populations. Blanks carry an explicit evidence status."""
import pandas as pd

from scope import HERE, V5_RESULTS
from report_metrics import KEYS, VALUES

def main():
    dev = pd.read_csv(V5_RESULTS / "validation/primary.csv").query("stratum=='all'")[["rq", *KEYS, *VALUES]]
    rows = [dev.assign(population="development_validation", status="available")]
    for population, status in [("historical_holdout", "awaiting_authorization"),
                               ("new_independent", "no_completed_evaluation")]:
        folder = HERE / "results" / population
        report = folder / "completion.json"
        if report.exists():
            import json
            status = json.loads(report.read_text())["status"]
        if status == "complete":
            cohort = pd.read_csv(folder / "primary.csv").query("stratum=='all'")
            data = dev[["rq",*KEYS]].merge(cohort[[*KEYS,*VALUES]], on=KEYS, how="left", validate="one_to_one")
        else:
            data = dev[["rq", *KEYS]].copy()
            for col in VALUES:
                data[col] = float("nan")
        rows.append(data.assign(population=population, status=status))
    pd.concat(rows,ignore_index=True).to_csv(HERE/"results/cross_population_evidence.csv",index=False)

if __name__ == "__main__":
    main()
