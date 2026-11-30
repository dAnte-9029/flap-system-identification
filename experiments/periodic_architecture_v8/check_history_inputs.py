"""Replay the real-history re-encoder input construction at archived decision origins."""
from diagnostics import *

for pop in ("development","historical_holdout"):
    native=population(pop)[0]
    ids=pd.read_parquet(native/"windows.parquet")
    hist={k:np.load(native/("h"+k.upper()+".npy"),mmap_mode="r") for k in ("raw","avg")}
    src=native.parents[1]/"source"/("samples_"+native.name+".parquet")
    samples=pd.read_parquet(src,columns=["flight_id","state_publication_us",*ATT,*CONTROLS]).groupby("flight_id")
    for trace,group in ids.groupby("trace"):
        times=group.decision_us.to_numpy()[:,None]*1e-6+np.arange(-20,1)*.02
        s=samples.get_group(group.flight.iloc[0]).sort_values("state_publication_us")
        ix=np.searchsorted(s.state_publication_us*1e-6,times+1e-12,"right")-1
        quat=s[ATT].to_numpy()[ix][:,:,[1,2,3,0]].reshape(-1,4)
        rot=Rotation.from_quat(quat).as_matrix()[:,:,[0,2]].reshape(len(group),21,6)
        with np.load(native/(trace+".npz")) as z:
            for k,h in hist.items():
                motion=[z[k+ch][z["pub"+ch].searchsorted(times+1e-12,"right")-1] for ch in "vw"]
                rebuilt=np.concatenate([*motion,s[CONTROLS].to_numpy()[ix],rot],axis=-1).astype("f")
                np.testing.assert_array_equal(rebuilt,h[group.index])
    print(pop,len(ids),"origin histories identical")
