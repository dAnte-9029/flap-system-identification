"""Evaluate whole residual curves using E38 decisions, then equal-weight dates."""
import numpy as np
import pandas as pd
from e38_plan import execute
from e38_replay import directed
from e40_fit import DAYS, LOCAL, OUT, T, cache, save, read, same, metadata, calibration


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def pairs(n, policy, e):
    # Donors x 42 branches, recomputing the stop for every observation stream.
    donor, t = np.indices((len(e), 42))
    d, j = donor.ravel(), t.ravel()
    stops = []
    scores = []
    for i, paths in enumerate(n):
        b = policy["b"][i]
        bank = paths.reshape(6, 6, 15, 2)[b // 6]

        def observe(ix, point):
            return bank[j[ix], 5, point, 0] + e[d[ix], point, 0]

        a = execute(
            observe, bank[j], T[j], policy["kind"][i, j], policy["theta"][i, j]
        ).reshape(t.shape)
        stops.append(a)
        outcomes = []
        for r in (a, b % 6):
            z = bank[t, r, 12:] + e[:, None, 12:]
            outcomes.append(
                ((abs(z[..., 0] - T[t, None]) <= 2) & (abs(z[..., 1]) <= 10)).all(-1)
            )
        scores.append(np.stack(outcomes, -1))
    return np.array(stops, dtype=np.int8), np.array(scores)


def main_pairs(s, idx):
    # idx maps each receiver to its own column in the full donor table.
    return dict(
        H=s[np.arange(len(idx)), idx].mean((0, 1)),
        X=s[:, idx].mean((0, 1, 2)),
        F6=s.mean((0, 1, 2)),
    )


def decompose(v):
    v.update(
        L_pair=v["X"] - v["H"],
        L_pool=v["F6"] - v["X"],
        L_reuse=v["I5"] - v["V5"],
        L_day=v["V5"] - v["F5"],
        size_cal=v["cal"] - v["I5"],
        size_outer=v["F5"] - v["F6"],
        gap=v["cal"] - v["H"],
    )
    v["L_size"] = v["size_cal"] + v["size_outer"]
    close(
        v["gap"], sum(v[k] for k in ("L_reuse", "L_day", "L_size", "L_pool", "L_pair"))
    )
    return {k: np.r_[x, x[0] - x[1]] for k, x in v.items()}


def outer(d, a, common, rows, t, prior):
    mask = common["day"] == d
    ids = rows[mask]
    n = common["n"][mask]
    cal, dates = calibration(d, a)
    others = np.unique(dates)
    six = cache(f"six{d}")
    five = [cache(f"five{d}_{h}") for h in others]
    for policy in [six, *five]:
        same(policy["origin"], a["origin"][ids])
    fact = read(f"facts{d}")
    full = fact["rows"]
    same(full, np.flatnonzero(a["full"] & (a["day"] == d)))
    assert fact["valid"].all()
    idx = np.searchsorted(full, ids)
    same(full[idx], ids)
    sign = a["sign"][full, None, None]
    e = directed(t[full, 6:, :5], sign) - directed(fact["paths"][:, 0], sign)
    assert e.shape == (len(full), 15, 2) and np.isfinite(e).all()
    stops, s = pairs(n, six, e)
    same(stops[np.arange(len(ids)), idx] + 5, prior["offset"][mask, 0])
    same(six["b"] % 6 + 5, prior["B"][mask])
    save(f"main{d}", stops=stops, hits=s, idx=idx, rows=full, residual=e)
    v = main_pairs(s, idx)
    if d == 11:
        same(v["H"], v["X"])
    v["cal"] = np.array([six[k].mean() for k in "AB"])
    matrix = []
    outer5 = []
    for h, policy in zip(others, five):
        train = dates != h
        same(cal["rows"][train], policy["train"])
        r, hits = pairs(n, policy, cal["residual"])
        same(r[:, train].transpose(0, 2, 1), policy["out"])
        for col, k in enumerate("AB"):
            close(
                np.einsum("idt,d->it", hits[..., col][:, train], policy["p"]), policy[k]
            )
        matrix.append([hits[:, dates == k].mean((0, 1, 2)) for k in others])
        r5, y5 = pairs(n, policy, e)
        outer5.append(y5.mean((0, 1, 2)))
        save(f"inner{d}_{h}", stops=r, hits=hits, outer_stops=r5, outer_hits=y5)
    mat = np.array(matrix)
    save(f"matrix{d}", T=mat, F5=outer5, days=others)
    diagonal = np.eye(6, dtype=bool)
    v.update(
        I5=mat[~diagonal].mean(0), V5=mat[diagonal].mean(0), F5=np.mean(outer5, axis=0)
    )
    print(d, len(ids), len(full), flush=True)
    return decompose(v)


def main():
    a, common, rows = metadata()
    assert all(
        (LOCAL / f"five{d}_{h}.npz").is_file() for d in DAYS for h in DAYS if d != h
    )
    with np.load(LOCAL.with_name("fwav00-e39") / "decisions.npz") as f:
        prior = {k: f[k] for k in ("origin", "B", "offset")}
    same(prior["origin"], common["origin"])
    t = read("data")["t"]
    same(np.sign(t[:, 5, 5]), a["sign"])
    daily = {d: outer(d, a, common, rows, t, prior) for d in DAYS}
    OUT.mkdir(exist_ok=True)
    summary = []
    day_rows = []
    leave = []
    for k in daily[DAYS[0]]:
        vals = np.stack([daily[d][k] for d in DAYS])

        def row(x):
            return dict(metric=k, A=x[0], B=x[1], G=x[2])

        summary.append(row(vals.mean(0)))
        for i, d in enumerate(DAYS):
            day_rows.append(dict(day=d, **row(vals[i])))
            leave.append(dict(removed=d, **row(np.delete(vals, i, axis=0).mean(0))))
    for name, v in [("summary", summary), ("daily", day_rows), ("deletions", leave)]:
        pd.DataFrame(v).to_csv(OUT / (name + ".csv"), index=False)
    print(pd.DataFrame(summary).set_index("metric") * 100)


if __name__ == "__main__":
    main()
