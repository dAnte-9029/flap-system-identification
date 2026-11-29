import hashlib
import json
import numpy as np
import pandas as pd
from protocol import *
import prepare

def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    version,d=registry("velocity_rate")
    sources=[ROOT/"configs/data/velocity_rate_dataset_registry.yaml",d/"dataset_manifest.json",d/"flight_provenance.json"]
    for part in ("train","validation"):
        sources.extend(d/f"{k}_{part}.parquet" for k in ("samples","native_vehicle_angular_velocity","native_encoder_count","windows","native_actuator_motors","native_actuator_servos"))
        sources.extend([HISTORY/f"{part}_windows.parquet",TAPES/f"{part}_ids.parquet"])
    rows=[dict(role="native or upstream cache",path=str(p),sha256=digest(p),bytes=p.stat().st_size) for p in sources]
    m={x["flight_id"]:x for x in json.loads((d/"flight_provenance.json").read_text()) if x["split"] in ("train","validation")}
    prepare.CACHE=CACHE;prepare.OUT=OUT
    for part in ("validation","train"):
        prepare.split_data(part,d,m)
        folder=CACHE/part
        archived=LEGACY/"results"/(part+"_windows.parquet")
        pd.testing.assert_frame_equal(pd.read_parquet(folder/"windows.parquet"),pd.read_parquet(archived))
        rows.append(dict(role="Phase I window identity",path=str(archived.relative_to(ROOT)),sha256=digest(archived),bytes=archived.stat().st_size))
        for p in sorted(folder.iterdir()):
            prior=ORIGINAL/"cache"/part/p.name
            actual=digest(p);old=digest(prior)
            if actual!=old:raise ValueError(f"Phase I cache mismatch: {p}")
            rows.append(dict(role="identical Phase I / II cache",path=str(p.relative_to(HERE)),sha256=actual,bytes=p.stat().st_size))
    pd.DataFrame(rows).to_csv(OUT/"input_sha256.csv",index=False)
    dump(OUT/"data_ready.json",dict(dataset=version,hashes=len(rows),partitions=["train","validation"],original=str(ORIGINAL)))
if __name__=="__main__":main()
