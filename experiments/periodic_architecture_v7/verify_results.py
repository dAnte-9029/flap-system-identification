"""Cross-check complete tables against the pre-existing evaluation and compiled artifacts."""
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from interactions import HERE, OUT, MODELS, METRICS
from paper_results import PAPER, POPS

def main():
    members=pd.read_csv(OUT/"supplemental_models.csv")
    assert len(members)==members.id.nunique()==27
    result={"supplemental_models":27,"populations":{}}
    for pop in POPS:
        directory=OUT/pop
        full=pd.read_parquet(directory/"statistics_all.parquet")
        frozen=(HERE.parent/"periodic_architecture_v5/results/validation" if pop=="development" else
                HERE.parents[2]/"periodic-dynamics-architecture-comparison-v6/experiments/periodic_architecture_v6/results/historical_holdout")
        original=pd.read_parquet(frozen/"C/statistics_all.parquet").query("variant=='moving' and kind=='rmse' and model!='persistence'")
        a=original.rename(columns={"train_steps":"steps","name":"path","seed_17":"seed17","seed_29":"seed29","seed_43":"seed43"})
        keys=["scope","start","horizon","path","model","steps","metric"]
        vals=["value","lo","hi","seed17","seed29","seed43"]
        a=a.set_index(keys)[vals].sort_index()
        b=full.query("lineage=='original' and kind=='rmse' and model!='persistence' and scope!='growth'").set_index(keys)[vals].sort_index()
        assert a.index.equals(b.index)
        np.testing.assert_allclose(a,b,rtol=2e-8,atol=2e-10)
        assert set(full.metric)==set(METRICS)
        assert len(full.query("kind=='history_horizon_pair' and metric=='vD' and scope=='full' and horizon==2"))==10
        for m in MODELS:
            for n in (25,100):
                growth=full.query("model==@m and steps==@n and kind=='rmse' and scope=='growth' and path=='C2'")
                assert len(growth)==20*9
        assert np.isfinite(full[vals].to_numpy()).all()
        pred=pd.read_csv(directory/"supplement/predictions.csv")
        assert len(pred)==27 and set(pred.weight_sha256)==set(members.sha256)
        result["populations"][pop]={"original_statistics_crosschecked":len(a),"largest_original_difference":float(abs(a-b).max().max()),"summary_rows":len(full),"supplemental_predictions":len(pred)}
    assert (PAPER/"results.pdf").stat().st_size>10000
    result["vector_figures"]=len(list(PAPER.glob("*growth.pdf")))
    result["compiled_pdf"]=subprocess.check_output(["pdfinfo",str(PAPER/"results.pdf")],text=True).split("Pages:")[1].splitlines()[0].strip()
    (OUT/"verification.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":main()
