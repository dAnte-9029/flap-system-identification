import hashlib
import pandas as pd
from study import *
def sha(file):
    with file.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()
def main():
    rows=[]
    def verify(p,expected,role):
        actual=sha(p)
        if actual!=expected:raise ValueError(f"Hash mismatch: {p}")
        rows.append(dict(role=role,path=str(p),sha256=actual,bytes=p.stat().st_size))
    for r in pd.read_csv(V2/"results/input_sha256.csv").itertuples():
        p=Path(r.path)
        if not p.is_absolute():p=(OLD if r.role.startswith("identical") else ROOT)/p
        verify(p,r.sha256,r.role)
    # Validate the frozen files used for 0.5 s comparisons against the committed archive.
    runs=pd.read_csv(V2/"results/runs.csv")
    for m,arm,s,n in reused():
        alias={"C1":"RAW","C2":"B1","C3":"AVG"}[arm]
        row=runs[(runs.model==m)&(runs.seed==s)&(runs.arm==alias)].iloc[0]
        verify(snapshot(m,arm,s,n,144),row.sha256,"Phase II selected weight")
    for part in ("train","validation"):
        base=CACHE/part;dest=EXT/part;dest.mkdir(parents=True,exist_ok=True)
        ids=pd.read_parquet(base/"windows.parquet")
        hist={task:np.load(base/("h"+task+".npy"),mmap_mode="r") for task in ("RAW","AVG")}
        np.testing.assert_array_equal(hist["RAW"][:,:,6:],hist["AVG"][:,:,6:])
        old={k+ch:np.load(base/(k+ch+".npy"),mmap_mode="r") for k in ("RAW","AVG","m","t") for ch in "vw"}
        blocks={ch:[None]*len(ids) for ch in "vw"}
        for trace,g in ids.groupby("trace"):
            with np.load(base/(trace+".npz")) as f:tr={k:f[k] for k in f.files}
            for row in g.itertuples():
                dec=row.decision_us*1e-6;i=row.Index
                for axis,ch in enumerate("vw"):
                    t=tr["t"+ch];pub=tr["pub"+ch]
                    histtime=dec+np.arange(-20,1)*.02
                    ix=pub.searchsorted(histtime+1e-12,"right")-1
                    assert np.all(pub[ix]<=histtime+1e-12) and np.all(tr["good"+ch][ix])
                    for key in ("RAW","AVG"):
                        np.testing.assert_array_equal(tr[key.lower()+ch][ix].astype("f"),hist[key][i,:,axis*3:axis*3+3])
                    l=t.searchsorted(dec,"right");h=t.searchsorted(dec+2,"right")
                    size=t.searchsorted(dec+np.array([.5,1.,2.]),"right")-l
                    assert (np.diff(size)>0).all() and tr["good"+ch][l:h].all() and t[l]>dec
                    values=[(t[l:h]-dec).astype("f"),tr["raw"+ch][l:h].astype("f"),tr["avg"+ch][l:h].astype("f")]
                    k=size[0];assert k==old["m"+ch][i].sum()
                    for key,vec in zip(("t","RAW","AVG"),values):np.testing.assert_array_equal(vec[:k],old[key+ch][i,:k])
                    blocks[ch][i]=(*values,size)
        for ch,items in blocks.items():
            lengths=np.stack([v[-1] for v in items]);maxlen=lengths[:,-1].max()
            np.save(dest/("length"+ch),lengths)
            for j,key in enumerate(("t","RAW","AVG")):
                dims=(len(ids),maxlen) if j==0 else (len(ids),maxlen,3)
                a=np.zeros(dims,"f")
                for i,v in enumerate(items):a[i,:len(v[j])]=v[j]
                np.save(dest/(key+ch),a)
        print(part,len(ids),flush=True)
    train=CACHE/"train";raw=np.load(train/"hRAW.npy");avg=np.load(train/"hAVG.npy")
    res=(raw[:,:,:6]-avg[:,:,:6]).astype(np.float64)
    np.savez(EXT/"statistics.npz",mean=raw.mean((0,1),dtype=np.float64).astype("f"),scale=raw.std((0,1),dtype=np.float64).clip(.05).astype("f"),res_scale=np.sqrt((res**2).mean((0,1))).clip(.05).astype("f"))
    for p in sorted(EXT.rglob("*")):
        if p.is_file():rows.append(dict(path=str(p.relative_to(HERE)),sha256=sha(p),bytes=p.stat().st_size,role="Phase III supervision or scales"))
    pd.DataFrame(rows).to_csv(OUT/"input_hashes.csv",index=False)
    dump(OUT/"data_ready.json",dict(files=len(rows),windows=[10383,2851],source=str(CACHE),prefix="all half-second masks, values and clocks equal"))
if __name__=="__main__":main()
