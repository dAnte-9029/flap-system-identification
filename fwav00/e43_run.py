"""E43. Only the executor sees scoring paths. Store choices before scoring."""
from pathlib import Path
import numpy as np
from e39_lock import inputs, T, get, directed, same
from e40_fit import calibration
from e42_replay import SPEC, MAIN, LEAF, K, DAYS, cohort
from e42_score import data, MODES

LOCAL = Path("/home/zn/fwav00-e43")
OUT = Path(__file__).with_name("diagnostics_e43")
EPS = 1e-9
OPTIONS = [np.flatnonzero(MAIN & (LEAF == l)) for l in range(36)]


def frozen():
    a, rows = cohort()
    mask = data("mask")
    same(mask["rows"], rows)
    same(mask["spec"], SPEC)
    for key in ("step", "block"):
        assert mask[key].shape == (143,252) and mask[key].all()
    day, policy, y, fact, old = inputs()
    same(policy["origin"], a["origin"][rows])
    donors = {}
    for d in DAYS:
        cal, dates = calibration(d, a)
        _, inv, counts = np.unique(dates, return_inverse=True, return_counts=True)
        np.testing.assert_allclose(cal["p"], 1/(6*counts[inv.ravel()]), atol=1e-15, rtol=0)
        donors[d] = cal["residual"], cal["p"]
    plans = get("common")["n"]
    for i, row in enumerate(rows):
        f = data(f"row{row}")
        assert f["row"] == row and f["origin"] == policy["origin"][i]
        new = directed(f["paths"], a["sign"][row])
        assert np.isfinite(new).all() and np.isfinite(old[i]).all()
        yield i, day[i], policy["b"][i], plans[i], new, donors[day[i]], old[i], y[i]-fact[i]


def streams(old, new, errors):
    for mode in MODES:
        for m in ([0] if mode == "N" else [1,2,3]):
            shift = 0. if mode == "raw" else errors[m]
            yield mode, m, old[m]+shift, new[m]+shift


def winner(ids, v):
    if v.max() <= EPS:
        return -1
    tied = ids[(v>EPS) & (v.max()-v<=EPS)]
    return tied[np.argmax(K[tied])]


def decide(l, target, k, n, corr, donors, level, current=None):
    """Current is absent for L. No observation array, stream or seed argument."""
    if not level:
        return -1, None
    ids = OPTIONS[l]
    ids = ids[K[ids]>=k]
    e, p = donors
    start = k-2
    if current is None:
        base = n[start:]+e[:,start:]
        paths = corr[ids,None,12:]+e[:,12:]
    else:
        delta = e[:,start:]-e[:,start,None]
        base = current+(n[start:]-n[start])+delta
        paths = current+(corr[ids,None,12:]-n[start])+delta[:,-3:]
    def success(x):
        return ((abs(x[...,0]-target)<=2) & (abs(x[...,1])<=10)).all(-1).astype(np.int8)
    allowed = (K[ids,None]==k) | (abs(base[:,K[ids]-k,1].T)<=10)
    values = (allowed*(success(paths)-success(base[:,-3:]))) @ p
    return winner(ids, values), values


def execute(l, target, n, corr, donors, observe, feedback):
    # -2 unvisited, -1 wait without positive proposal or outside band.
    trace = np.full(7,-2)
    values = np.full((7,12),np.nan)
    for k in np.unique(K[OPTIONS[l]]):
        x = observe(k-2)
        level = bool(abs(x[1])<=10)
        u, v = decide(l,target,k,n,corr,donors,level,x if feedback else None)
        trace[k-7] = u
        if v is not None:
            values[k-7,:len(v)] = v
        if u>=0 and K[u]==k:
            return u, trace, values
    return -1, trace, values


def save(name, **arrays):
    dest = LOCAL / (name+".npz")
    if dest.exists():
        with np.load(dest) as prev:
            same(sorted(prev.files),sorted(arrays))
            for key, value in arrays.items():
                np.testing.assert_array_equal(prev[key],value)
        return
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.chmod(0o400)
    tmp.replace(dest)


def main():
    LOCAL.mkdir(mode=0o700,exist_ok=True)
    for i,d,b,plans,new,donors,old,errors in frozen():
        records = []
        for mode,m,base,_ in streams(old,new,errors):
            for feedback in (False,True):
                for l,target in zip(b,T):
                    records.append(execute(l,target,plans[l],new[0],donors,
                                           lambda j: base[l,j].copy(),feedback))
        action,trace,v = map(np.stack,zip(*records))
        save(f"lock{i}",b=b,action=action.reshape(7,2,42),
             trace=trace.reshape(7,2,42,7),v=v.reshape(7,2,42,7,12))
        if i%20==0:
            print(i,d,flush=True)


if __name__=="__main__":
    main()
