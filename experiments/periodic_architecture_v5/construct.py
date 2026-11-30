"""Rebuild both upstream admission caches and the six-axis cohort using the historical producers."""
import argparse
import importlib.util
import numpy as np
import pandas as pd
import yaml
from frozen import *


def source(name,file):
    spec=importlib.util.spec_from_file_location(name,file)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(part, allow_test=False):
    partition_gate(part,allow_test)
    version,root=registry("velocity_rate")
    config=yaml.safe_load((ROOT/"configs/data/velocity_rate_dataset_registry.yaml").read_text())
    provenance={a["flight_id"]:a for a in json.loads((root/"flight_provenance.json").read_text()) if a["split"]==part}
    dest=LOCAL/part
    dest.mkdir(parents=True,exist_ok=False)
    archive=OUT/part;archive.mkdir(parents=True,exist_ok=True)
    hist=dest/"history";tapes=dest/"tapes";native=dest/"native"
    hist.mkdir();tapes.mkdir()
    old=source("history_producer",HERE.parent/"history_slow_fast_v1/prepare.py")
    commands=source("control_producer",HERE.parent/"controlled_slow_fast_v1/controls.py")
    phase1=source("cycle_producer",V1/"prepare.py")
    old.prepare(root,part,hist,config,allow_test=allow_test)
    commands.prepare(root,hist,tapes,part)
    phase1.split_data(part,root,provenance,history_dir=hist,tape_dir=tapes,cache_dir=native,output_dir=archive,track_exclusions=True)
    folder=native/part
    ids=pd.read_parquet(folder/"windows.parquet")
    history=pd.read_parquet(hist/f"{part}_windows.parquet")
    tape=pd.read_parquet(tapes/f"{part}_ids.parquet").merge(history,on="window_id",validate="one_to_one")
    registered=pd.read_parquet(root/f"windows_{part}.parquet",columns=["flight_id","history_us","horizon_us"],
                              filters=[("history_us","==",500000),("horizon_us","==",2000000)])
    cov=pd.read_csv(archive/f"coverage_{part}.csv").set_index("flight").reindex(provenance)
    cov["group"]=[provenance[f]["sampling_group"] for f in cov.index]
    cov["date"]=[provenance[f]["flight_date"] for f in cov.index]
    cov["registered"]=registered.flight_id.value_counts()
    cov["history_qualified"]=history.flight_id.value_counts()
    cov["control_qualified"]=tape.flight_id.value_counts()
    for col in ["registered","history_qualified","control_qualified","candidates","admitted"]:
        cov[col]=cov[col].fillna(0).astype(int)
    cov["history_excluded"]=cov.registered-cov.history_qualified
    cov["control_excluded"]=cov.history_qualified-cov.control_qualified
    cov.to_csv(archive/"admission_by_flight.csv")
    cov.groupby("date")[["registered","history_qualified","control_qualified","candidates","admitted"]].sum().to_csv(archive/"admission_by_date.csv")
    date_status(cov).to_csv(archive/"date_status.csv")
    ids.to_parquet(archive/"windows.parquet",index=False)
    # Only the most recent complete period available at the decision can define the fixed-period sensitivity.
    encoder=pd.read_parquet(root/f"native_encoder_count_{part}.parquet").groupby("flight_id")
    periods=[]
    for f,g in ids.groupby("flight"):
        et,av,_,T=phase1.clocks(encoder.get_group(f),provenance[f]["transmission_ratio"])
        dec=g.decision_us.to_numpy()*1e-6;ix=av.searchsorted(dec,"right")-1
        assert (ix>=0).all() and (av[ix]<=dec).all() and (et[ix]<=dec).all()
        dur=T[ix]
        periods.append(g[["window","flight"]].assign(known_period=dur,period_valid=np.isfinite(dur)&(dur>=.06)&(dur<=.6)&(dec-et[ix]<=.05)))
    timing=pd.concat(periods).sort_index() if periods else pd.DataFrame(columns=["window","flight","known_period","period_valid"])
    timing.to_parquet(archive/"periods.parquet",index=False)
    compare={}
    if part=="validation":
        for f,ref in [(hist/"validation_windows.parquet",phase1.HISTORY/"validation_windows.parquet"),
                      (tapes/"validation_ids.parquet",phase1.TAPES/"validation_ids.parquet")]:
            pd.testing.assert_frame_equal(pd.read_parquet(f),pd.read_parquet(ref))
        ref=MAIN/".worktrees/periodic-dynamics-architecture-comparison-v2/experiments/periodic_architecture_v2/results/cache/validation"
        assert {p.name for p in folder.iterdir()}=={p.name for p in ref.iterdir()}
        for p in folder.iterdir():
            assert sha(p)==sha(ref/p.name),p
        oldtime=pd.read_parquet(V2/"results/validation_history_support.parquet")
        pd.testing.assert_frame_equal(timing,oldtime[timing.columns],check_names=False)
        compare=dict(history_identity_match=True,command_identity_match=True,native_cache_files_identical=len(list(folder.iterdir())),known_period_match=True)
    inputs=[root/"dataset_manifest.json",root/"flight_provenance.json",root/f"windows_{part}.parquet",root/f"samples_{part}.parquet"]
    inputs.extend(root/f"native_{k}_{part}.parquet" for k in old.TOPICS)
    pd.DataFrame([dict(path=str(p),sha256=sha(p)) for p in inputs]).to_csv(archive/"sources.csv",index=False)
    dump(archive/"construction.json",dict(part=part,version=version,history=len(history),control=len(tape),flights=ids.flight.nunique(),
                                          windows=len(ids),**compare))

def date_status(cov):
    days=cov.groupby("date").agg(registered_flights=("group","size"),main_flights=("group",lambda g:int((g=="main_50hz").sum())),
                                 admitted_flights=("admitted",lambda g:int((g>0).sum())),windows=("admitted","sum"))
    days["status"]=np.select([days.main_flights.eq(0),days.windows.eq(0)],["outside_sampling_group","no_admitted_window"],default="evaluable")
    return days

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("part",choices=["validation","test"])
    p.add_argument("--authorized-test",action="store_true")
    args=p.parse_args();build(args.part,args.authorized_test)
