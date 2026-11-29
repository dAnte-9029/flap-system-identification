"""Archive frozen window identities, training histories and partition-by-rate coverage."""
import json
import shutil
import pandas as pd
import numpy as np
import torch
from common import *
def main():
    d=registry("velocity_rate")[1]
    for split in ("train","validation"):
        shutil.copyfile(CACHE/split/"windows.parquet",OUT/(split+"_windows.parquet"))
        cov=pd.read_csv(OUT/f"coverage_{split}.csv").set_index("flight")
        for topic,key in (("vehicle_local_position","velocity"),("vehicle_angular_velocity","angular_rate")):
            data=pd.read_parquet(d/f"native_{topic}_{split}.parquet",columns=["flight_id","timestamp_sample_us","in_reviewed_flight"])
            med=data[data.in_reviewed_flight].groupby("flight_id").timestamp_sample_us.apply(lambda t:1e6/np.median(np.diff(t)))
            cov[key+"_hz"]=med
        cov.to_csv(OUT/f"sampling_coverage_{split}.csv")
    runs=[];history=[]
    for m in MODELS:
        for task in TASKS:
            for seed in SEEDS:
                root=OUT/"members"/f"{m}_{task}_{seed}"
                cfg=json.loads((root/"config.json").read_text())
                done=json.loads((root/"complete.json").read_text())
                df=pd.read_csv(root/"epochs.csv")
                assert np.array_equal(df.epoch,np.arange(1,25))
                assert cfg["updates"]==done["steps"]==df.updates.iloc[-1]==984
                for kind in ("best","last"):
                    ck=torch.load(root/(kind+".pt"),map_location="cpu",weights_only=True)
                    assert ck["config"]["parameters"]==cfg["parameters"] and ck["epoch"]==(done["best_epoch"] if kind=="best" else 24)
                    if kind=="best":assert abs(ck["score"]-df.validation.min())<1e-6
                assert df.parameter_delta.iloc[-1]>0 and np.isfinite(df.select_dtypes("number")).all().all()
                runs.append({**cfg,**done})
                history.append(df.assign(model=m,task=task,seed=seed))
    pd.DataFrame(runs).to_csv(OUT/"members.csv",index=False)
    pd.concat(history,ignore_index=True).to_csv(OUT/"training_curves.csv",index=False)
if __name__=="__main__":main()
