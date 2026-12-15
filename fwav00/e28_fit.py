"""Freeze E0 prefixes, N-only regressions and cross-fitted scenario samples."""
import numpy as np
import pandas as pd
from e27_solve import (
    metadata,
    n_candidates,
    LOCAL as OLD,
    OUT as PREV,
    ROOT,
    E25,
    PREFIX,
    TABLE,
    NAMES,
    DAYS,
    load,
    directed,
    observe,
    T,
    EPS,
)

LOCAL = OLD.with_name("fwav00-e28")
OUT = PREV.with_name("diagnostics_e28")


def weights(days):
    unique, idx, n = np.unique(days, return_inverse=True, return_counts=True)
    return 1 / (len(unique) * n[idx])


def fit(x, w, days):
    p = weights(days)
    h = observe(x, 0)
    center = np.zeros((4, 2))
    baseline = np.full(4, p @ w)
    seen = np.bincount(h, minlength=4) > 0
    for k in np.flatnonzero(seen):
        keep = h == k
        center[k] = np.average(x[keep], axis=0, weights=p[keep])
        baseline[k] = np.average(w[keep], weights=p[keep])
    a = (x - center[h]) * np.sqrt(p[:, None])
    b = (w - baseline[h]) * np.sqrt(p)
    beta, _, rank, _ = np.linalg.lstsq(a, b, rcond=1e-12)
    return dict(
        center=center,
        baseline=baseline,
        seen=seen,
        beta=beta,
        rank=rank,
        U=p @ w,
        ubar=p @ x[:, 0],
    )


def predict(model, x):
    h = observe(x, 0)
    s = model["baseline"][h]
    c = s + np.where(model["seen"][h], (x - model["center"][h]) @ model["beta"], 0.0)
    return np.stack([np.full_like(s, model["U"]), s, c], -1), ~model["seen"][h]


def lock(name, **arrays):
    path = LOCAL / (name + ".npz")
    if path.exists():
        with np.load(path) as data:
            assert set(arrays) == set(data.files)
            for k, value in arrays.items():
                np.testing.assert_array_equal(data[k], value)
    else:
        np.savez(path, **arrays)


def main():
    required = [
        OLD / "locked.npz",
        OLD / "evaluation.npz",
        ROOT / "events.pkl",
        E25 / "L.pkl",
    ]
    for d in DAYS:
        required.extend([OLD / f"cal{d}.npz", ROOT / f"paths{d}.pkl"])
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    df, t, x, sub = metadata()
    coverage = pd.read_csv(PREV / "coverage.csv").set_index("day")
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    n = n_candidates(sub)
    with np.load(OLD / "locked.npz") as data:
        np.testing.assert_array_equal(data["origin"], sub.index)
        np.testing.assert_array_equal(data["idx"], sub.idx)
        code = data["trees"][:, NAMES.index("E0")]
    assert (TABLE[code] == TABLE[code, 0, None]).all()
    lock(
        "prefix",
        origin=sub.index,
        idx=sub.idx,
        day=sub.day,
        fid=sub.fid,
        sign=sub.sign,
        prefix=PREFIX[code],
        leaf=TABLE[code, 0],
        n=np.stack([n[i] for i in sub.index]),
    )
    records = []
    for d in DAYS:
        rows = x[x.day != d]
        train = load(f"fit{d}")["train"]
        np.testing.assert_array_equal(train, df.index[df.day != d])
        assert (
            rows.idx.isin(train).all() and len(rows) == coverage.loc[d, "calibration"]
        )
        assert set(rows.day) == set(DAYS) - {d}
        with np.load(OLD / f"cal{d}.npz") as cache:
            np.testing.assert_array_equal(rows.index, cache["origin"])
            np.testing.assert_array_equal(rows.idx, cache["idx"])
            sign = rows.sign.values[:, None, None]
            e = directed(t[rows.idx, 6:, :5], sign) - directed(cache["paths"], sign)
        assert np.isfinite(e).all()
        features = e[:, 1]
        w = e[:, 9, 0] - features[:, 0]
        dates = rows.day.values
        p = weights(dates)
        model = fit(features, w, dates)
        eta = np.empty_like(w)
        fallbacks = 0
        ranks = []
        for g in np.unique(dates):
            test = dates == g
            inner = fit(features[~test], w[~test], dates[~test])
            pred, miss = predict(inner, features[test])
            eta[test] = w[test] - pred[:, 2]
            ranks.append(inner["rank"])
            fallbacks += int(miss.sum())
        xi = eta - p @ eta
        assert abs(p @ xi) < EPS
        lock(
            f"fit{d}",
            **model,
            origin=rows.index,
            idx=rows.idx,
            days=dates,
            x=features,
            w=w,
            p=p,
            eta=eta,
            xi=xi,
            roll=e[:, 9, 1],
        )
        records.append(
            dict(
                day=d,
                starts=sum(sub.day == d),
                flights=sub[sub.day == d].fid.nunique(),
                rows=len(rows),
                rank=model["rank"],
                beta_yaw=model["beta"][0],
                beta_roll=model["beta"][1],
                inner_min_rank=min(ranks),
                inner_fallback=fallbacks,
                xi_mean=p @ xi,
            )
        )
    assert sum(r["rows"] for r in records) == 1482
    pd.DataFrame(records).to_csv(OUT / "fits.csv", index=False)
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    main()
