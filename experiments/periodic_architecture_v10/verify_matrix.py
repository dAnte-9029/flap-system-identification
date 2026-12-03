"""Verify publication tables, prediction identities, interval partitions and PDF exports."""
import json
import subprocess
import pandas as pd
import numpy as np
from analyze import HERE, OUT, METRICS, PATHS, MODELS, SEEDS
from frozen_scores import digest


def main():
    members=pd.read_csv(OUT/"matrix_135.csv")
    new=members.query("phase=='X'").set_index("id")
    assert len(new)==27
    record={"models":len(members),"new":len(new),"populations":{}}
    for pop,flights,windows in (("development",27,2851),("historical_holdout",28,3382)):
        source=OUT/pop/"supplement"
        verified=json.loads((source/"verification.json").read_text())
        assert (verified["flights"],verified["windows"])==(flights,windows)
        forecasts=pd.read_csv(source/"predictions.csv").set_index("id").sort_index()
        pd.testing.assert_series_equal(forecasts.weight_sha256,new.weight_sha256.sort_index(),check_names=False)
        for i in forecasts.index:
            assert digest(source/"predictions"/(i+".npy"))==forecasts.at[i,"prediction_sha256"]
        stats=pd.read_parquet(OUT/pop/"paired_statistics.parquet")
        perf=stats.query("kind=='performance'")
        assert len(perf)==(4+4+4+20)*5*4*3*9
        np.testing.assert_allclose(stats.value,stats[["seed17","seed29","seed43"]].mean(axis=1))
        assert (stats.lo<=stats.hi).all()
        for scope in ("interval","growth"):
            ranges=perf.query("scope==@scope")[["start","horizon"]].drop_duplicates().sort_values("start")
            np.testing.assert_allclose(ranges.start.iloc[1:],ranges.horizon.iloc[:-1])
            assert ranges.start.min()==0 and ranges.horizon.max()==2
        fixed=perf.query("scope=='full'").set_index(["model","path","steps","horizon","metric"])
        for r in stats.query("kind=='gain' and scope=='full'").itertuples():
            def lookup(k):return fixed.at[(r.model,r.path,k,r.horizon,r.metric),"value"]
            assert abs(r.value-(lookup(r.previous_steps)-lookup(r.steps)))<1e-9
        files=list((HERE/"paper"/pop).glob("*.pdf"))
        for f in files:
            # An empty image list verifies that the lines, labels and bands are vector objects.
            assert len(subprocess.check_output(["pdfimages","-list",str(f)],text=True).strip().splitlines())==2
        record["populations"][pop]=dict(**verified,predictions=len(forecasts),performance_rows=len(perf),
            paired_statistics_rows=len(stats),vector_figures=len(files),historical_agreement=(OUT/pop/"inherited_metric_check.txt").read_text().strip())
    pages=subprocess.check_output(["pdfinfo",str(HERE/"paper/supplement.pdf")],text=True)
    record["compiled_pages"]=int(next(line.split()[-1] for line in pages.splitlines() if line.startswith("Pages:")))
    (OUT/"release_checks.json").write_text(json.dumps(record,indent=2)+"\n")

if __name__=="__main__":
    main()
