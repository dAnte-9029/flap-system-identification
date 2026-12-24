from itertools import combinations, permutations
import sys
from interface import Mission, cfg, table, sha256, local, Path, np, pd
from score import risk, cols, periods

seeds = cfg["seeds"]


def archives(m):
    hashes = table("harmonic_history_v21","sha256.csv")
    files = {Path(r.file).name:r for r in hashes.itertuples()}
    for n in ("train.csv.gz","train_y.npy","train_u.npy","train_phase.npy"):
        assert files[n].sha256 == m.src[n][1]
    out = {}
    for model,arm in zip(("W","Full","F"),("wide","Full","M14M10_T3")):
        for seed in seeds:
            a = np.full((len(m.rows),50,6),np.nan)
            for f,i in m.rows.groupby("fold").indices.items():
                r = files[f"{arm}_{seed}_fold{f}.npy"]
                assert sha256(Path(r.file).read_bytes()).hexdigest() == r.sha256
                v = np.load(r.file)
                assert v.shape == (len(i),50,8)
                a[i] = v[:,:,2:]
            assert np.isfinite(a).all()
            out[model,seed] = a
    return out


def members(m, files, support):
    mask = m.ts if support=="TS" else np.ones(len(m.rows),bool)
    d = m.rows[mask]
    y = m.labels(m.index[mask])
    result = {}
    def add(name, seed, a):
        result.setdefault(name,{})[str(seed)] = risk(d,a-y)
    add("hold","fixed",m.y[mask,25:26,2:])
    if support=="TS":
        old = table("p1_horizon_1c","A_bands.csv.gz")
        with np.load(local["b"]/"locked.npz") as b, np.load(local["c"]/"fits/normal.npz") as c:
            for method in ("ridge","rbf"):
                for arm in "B BL BH BLH BR BLHR BRL BRH".split():
                    name = method+"_"+arm
                    a = c[name] if arm in ("BRL","BRH") else b[method+"_main_"+arm]
                    add(name,"fixed",a)
                    ref = old[(old.method==method)&(old.item==arm)]
                    for r in ref.itertuples(index=False,name=None):
                        if r[4] in periods and r[2] in cols:
                            np.testing.assert_allclose(result[name]["fixed"][:,periods.index(r[4]),cols.index(r[2])],
                                                       r[-12:],rtol=1e-8,atol=1e-12)
    for (name,s),a in files.items():
        add(name,s,a[mask])
    for name,pairs in (("B4",zip(seeds,seeds)),("WW",combinations(seeds,2)),("X",permutations(seeds,2))):
        for s,t in pairs:
            left = "W" if name=="WW" else "Full"
            key = f"{s}+{t}"
            add(name,key,(files[left,s][mask]+files["W",t][mask])/2)
            result.setdefault(name+"single",{})[key] = (result[left][str(s)]+result["W"][str(t)])/2
    return result


def summary(support, members, days, folds, weights):
    avg = {k:np.mean(list(v.values()),0) for k,v in members.items()}
    np.testing.assert_allclose(avg["WWsingle"],avg["W"])
    np.testing.assert_allclose(avg["Xsingle"],avg["B4single"])
    rows, details, ci = [], [], []
    for name,a in avg.items():
        if name.endswith("single"):
            continue
        for period,b,w in zip(periods,a.mean(0),avg["W"].mean(0)):
            for axis,v,r in zip(cols,b,w):
                rows.append((support,name,period,axis,v,np.sqrt(v),r-v,np.sqrt(v)-np.sqrt(r),
                             100*(np.sqrt(v/r)-1)))
    def compare(name,ref,cand,unit,rs,cs,interval=False):
        for p in ["near","far","mean2","centered"]:
            for axis in (["vel","rate"] if p=="near" else ["vx","vy","xy","p","q","vel","rate"]):
                ix = (slice(None),periods.index(p),cols.index(axis))
                a,b = rs[ix],cs[ix]
                def metrics(x,y):
                    return [x,y,x-y,np.sqrt(x),np.sqrt(y),np.sqrt(y)-np.sqrt(x),100*(np.sqrt(y/x)-1)]
                if interval:
                    vals = metrics(weights@a,weights@b)
                    lo,hi = np.quantile(vals,cfg["quantiles"],axis=1)
                    for label,values in zip(("mean","lo","hi"),(metrics(a.mean(),b.mean()),lo,hi)):
                        ci.append((support,name,p,axis,label,*values))
                    groups = [(d,a[i],b[i]) for i,d in enumerate(days)]
                    groups += [("drop"+d,(a.sum()-a[i])/11,(b.sum()-b[i])/11) for i,d in enumerate(days)]
                    groups += [(f"fold{f}",a[folds==f].mean(),b[folds==f].mean()) for f in range(3)]
                else:
                    groups = [(unit,a.mean(),b.mean())]
                for g,x,y in groups:
                    details.append((support,name,p,axis,g,*metrics(x,y)))
    for cand,ref in [("B4","W"),("WW","W"),("X","W"),("B4","WW"),("Full","W"),("F","W"),
                     ("B4","B4single"),("WW","WWsingle"),("X","Xsingle"),("B4single","W")]:
        name = cand+"-vs-"+ref
        compare(name,ref,cand,None,avg[ref],avg[cand],True)
        if ref=="WW":
            continue
        for key,v in members[cand].items():
            base = (members["W"][key.split("+")[-1]] if ref=="W" and cand!="WW"
                    else members["WWsingle" if cand=="WW" else ref][key])
            compare(name,ref,cand,key,base,v)
    return rows,details,ci


def run(dest):
    dest.mkdir()
    m = Mission()
    files = archives(m)
    df = m.rows.groupby("date").fold.first()
    rng = np.random.default_rng(cfg["rng"])
    weights = rng.multinomial(12,np.full(12,1/12),cfg["draws"])/12
    results = [summary(s,members(m,files,s),df.index,df.values,weights) for s in cfg["support"]]
    metrics = "ref candidate gain ref_root candidate_root delta pct"
    for name,header,sets in zip(("scores","groups","intervals"),
            ("mse root gain delta pct","unit "+metrics,"stat "+metrics),zip(*results)):
        frame = pd.DataFrame(sets[0]+sets[1],columns=("support model period axis "+header).split())
        frame.to_csv(dest/(name+".csv.gz"),index=False,float_format="%.10g",
                     compression={"method":"gzip","mtime":0})


if __name__ == "__main__":
    run(Path(sys.argv[1]))
