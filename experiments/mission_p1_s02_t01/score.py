"""Keyed daily sufficient statistics, with time demeaning within each window."""
from interface import axes, cfg, np, pd

cols = axes + ["xy","vel","rate"]
periods = [str(20*i) for i in range(1,51)] + list(cfg["bands"]) + ["mean2","centered"]


def risk(rows, error):
    e = np.asarray(error,dtype=float)
    if e.shape != (len(rows),50,6) or not np.isfinite(e).all():
        raise ValueError("expected finite N x 50 x 6 errors")
    far = e[:,25:]
    mu = far.mean(1,keepdims=True)
    sq = e**2
    parts = [sq[:,a:b].mean(1) for a,b in cfg["bands"].values()]
    parts.extend([mu[:,0]**2, ((far-mu)**2).mean(1)])
    np.testing.assert_allclose(parts[2],parts[-2]+parts[-1],atol=1e-13,rtol=1e-12)
    np.testing.assert_allclose(parts[3],np.average(parts[:3],axis=0,weights=[10,15,25]),
                               atol=1e-13,rtol=1e-12)
    w = np.concatenate([sq,np.stack(parts,1)],1)
    flights = {g:w[i].mean(0) for g,i in rows.groupby(["date","flight"]).indices.items()}
    daily = np.stack([np.mean([v for (d,_),v in flights.items() if d==day],0)
                      for day in sorted(rows.date.unique())])
    return np.concatenate([daily]+[a.sum(2,keepdims=True) for a in
                                   (daily[:,:,:2],daily[:,:,:3],daily[:,:,3:])],2)


def score(m, fold, keys, pred, support="TS"):
    """Require complete evaluation coverage. Returns sorted days x periods x cols MSE."""
    i = m.positions(fold,"eval",keys)
    if len(keys) != len(m.keys(fold,support=support)) or (support=="TS" and not m.ts[i].all()):
        raise ValueError("unmatched support")
    if np.shape(pred) != (len(i),50,6):
        raise ValueError("predictions must match keys x 50 x 6")
    return risk(m.rows.iloc[i],np.asarray(pred)-m.labels(keys))
