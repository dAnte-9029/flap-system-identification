"""Score the two locked rules, keeping misses on the full task denominator."""
import numpy as np
import pandas as pd
from e38_score import settle
from e42_score import hits, ready
from e43_run import LOCAL, OUT, MODES, DAYS, MAIN, K, LEAF, frozen, streams, save, same


def score(b,old,new,actions):
    base = hits(old)[1]
    viable = hits(new)[1] & (MAIN & ready(old))[:,None] & (LEAF[:,None]==b)
    B = base[b,np.arange(42)]
    O0 = (base & (np.arange(36)[:,None]//6==b//6)).any(0)
    OB = B | viable.any(0)
    out = dict(B_S=B,O0=O0,OB=OB,R_B=OB&~B,R_old=OB&~B&O0,R_new=OB&~O0)
    for rule,u in zip("BLF",[np.full(42,-1),*actions]):
        fired = u>=0
        path = old[b].copy()
        path[fired] = new[u[fired]]
        y,w = settle(path[None,None])
        y,w = y.ravel(),w.ravel()
        out[rule+"_W"] = w
        out[rule+"_J"] = np.repeat(w[::2]&w[1::2],2)
        if rule=="B":
            same(y,B)
            continue
        assert (y<=OB).all()
        miss = OB & ~B & ~y
        when = K[u]
        late = (viable & (K[:,None]>=when)).any(0)
        other = (viable & (K[:,None]==when)).any(0)
        lost = B & ~y
        rescued = ~B & y & O0
        fields = dict(S=y,trigger=fired,C_old=rescued,C_new=~O0&y,L_loss=lost,
                      G=rescued.astype(int)-lost,M=miss,never=miss&~fired,
                      missed=miss&fired&~late,direction=miss&fired&other,
                      early=miss&fired&late&~other)
        out.update({rule+"_"+key:v for key,v in fields.items()})
    out["H"] = out["F_G"]-out["L_G"]
    return out


def reference(num,table):
    return pd.read_csv(OUT.with_name(f"diagnostics_e{num}")/(table+".csv"),
                       float_precision="round_trip")


def aggregate(mode,t):
    r = t.mean().to_dict()
    for p in ("L_","F_"):
        r[p+"ratio"] = r[p+"G"]/r["R_old"] if r["R_old"] else np.nan
        for key in ("B_S","Z_S","B_J"):
            r[p+"minus_"+key] = r[p+key[-1]]-r[key]
    r["strong_gap"] = r["F_S"]-max(r["B_S"],r["Z_S"])
    return dict(stream=mode,**r)


def main():
    OUT.mkdir(exist_ok=True)
    ref = reference(41,"daily").set_index(["stream","day"])
    rows = []
    for i,d,b,_,new,_,old,errors in frozen():
        with np.load(LOCAL/f"lock{i}.npz") as f:
            same(f["b"],b)
            actions = f["action"]
        cases = []
        for action,(mode,m,x,z) in zip(actions,streams(old,new,errors),strict=True):
            events = score(b,x,z,action)
            cases.append(events)
            rows.append(dict(stream=mode,day=d,**{k:v.mean() for k,v in events.items()}))
        save(f"score{i}",**{k:np.stack([c[k] for c in cases]) for k in events})
    daily = pd.DataFrame(rows).groupby(["stream","day"]).mean().join(ref[["Z_S","Z_J"]])
    tables = dict(summary=[],daily=[],deletions=[])
    for mode in MODES:
        t = daily.loc[mode]
        tables["summary"].append(aggregate(mode,t))
        for d in DAYS:
            tables["daily"].append(dict(day=d,**aggregate(mode,t.loc[[d]])))
            tables["deletions"].append(dict(removed=d,**aggregate(mode,t.drop(d))))
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)
    print(pd.DataFrame(tables["summary"]).T)


if __name__=="__main__":
    main()
