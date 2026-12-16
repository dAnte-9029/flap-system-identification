"""Shared stopping grid, with each training B planned without its own date."""
from itertools import product
import numpy as np
import pandas as pd
from e38_plan import baseline, TARGET, EPS
from e40_fit import training
from e41_replay import DAYS, E37, OUT, save, read, same

T = TARGET.ravel()
GRID = np.array(list(product(range(-2, 3), repeat=3)))
ZERO = np.flatnonzero((GRID == 0).all(1)).item()
METHODS = "ZIFD"


def bank(paths, b):
    return paths.reshape(6, 6, 15, 2)[b // 6]


def stop(n, active, theta):
    # A column of decisions for each branch. The only observed path is r=10.
    exits = np.full((len(theta), 42), 5, dtype=np.int8)
    f = []
    for k in range(5):
        j = k + 3
        err = active[:, j] - n[:, k, j]
        earlier = active[:, j - 2, 0] - n[:, k, j - 2, 0]
        x = err[:, 0] + n[:, k, 12:, 0].mean(-1) - T
        v = np.clip((err[:, 0] - earlier) / 2, -1, 1)
        p = np.clip(err[:, 1] / 10, -1, 1)
        pred = x + theta[:, 0, None] + theta[:, 1, None] * v + theta[:, 2, None] * p
        exits[(exits == 5) & (pred >= 0)] = k
        f.append(pred)
    return exits, np.stack(f, -1)


def outcomes(z, exits, f):
    ok = (abs(z[..., 0] - T[:, None, None]) <= 2) & (abs(z[..., 1]) <= 10)
    chosen = ok[np.arange(42), exits]
    y = chosen[..., 12:].all(-1)
    w = (chosen[..., 3:-2] & chosen[..., 4:-1] & chosen[..., 5:]).any(-1)
    assert (y <= w).all()
    target = z[:, :5, 12:, 0].mean(-1) - T[:, None]
    return y, w, ((f - target) ** 2).mean((1, 2))


def choose(s, mse):
    def best(score, ix):
        tied = ix[score[ix] >= score[ix].max() - EPS]
        return min(
            tied,
            key=lambda i: (GRID[i] @ GRID[i], abs(GRID[i, 1:]).sum(), tuple(GRID[i])),
        )

    all_ids = np.arange(125)
    z = ZERO
    i = best(s, all_ids[(GRID[:, 1:] == 0).all(1)])
    f = best(-mse, all_ids)
    d = best(s, all_ids)
    assert (
        s[d] + EPS >= max(s[i], s[f]) and s[i] + EPS >= s[z] and mse[f] <= mse[d] + EPS
    )
    return np.array([z, i, f, d])


def calibration(d):
    with np.load(E37 / f"cal{d}.npz") as f:
        assert f["valid"].all()
        return f["rows"], f["residual"]


def fit(d):
    a = read(f"replay{d}")
    rows, e = calibration(d)
    same(rows, a["rows"])
    dates = a["day"]
    assert d not in dates and np.isfinite(e).all()
    kept = np.flatnonzero(a["keep"])
    day = dates[kept]
    pools = {h: training(e, dates, h) for h in np.unique(day)}
    results = []
    for n, row in zip(a["n"], kept):
        idx, res, p = pools[dates[row]]
        assert dates[row] not in dates[idx] and len(set(dates[idx])) == 5
        b = baseline(n, res, p, TARGET).ravel()
        group = bank(n, b)
        z = group + e[row]
        r, pred = stop(group, z[:, 5], GRID)
        y, w, mse = outcomes(z, r, pred)
        results.append((b, r, y, mse))
    b, r, y, loss = map(np.stack, zip(*results))

    def avg(v):
        return np.mean([v[day == h].mean(0) for h in np.unique(day)], 0)

    s = avg(y.mean(-1))
    mse = avg(loss)
    chosen = choose(s, mse)
    save(
        f"grid{d}",
        day=day,
        origin=a["origin"][kept],
        rows=rows[kept],
        b=b,
        exits=r,
        y=y,
        loss=loss,
        s=s,
        mse=mse,
        chosen=chosen,
    )
    return GRID[chosen], [
        dict(
            day=d,
            method=name,
            bias=GRID[i, 0],
            trend=GRID[i, 1],
            roll=GRID[i, 2],
            boundary=bool((abs(GRID[i]) == 2).any()),
            S=s[i],
            MSE=mse[i],
        )
        for name, i in zip(METHODS, chosen)
    ]


def main():
    gate = read("coverage")
    same(gate["folds"], DAYS)
    params = []
    table = []
    for d in DAYS:
        theta, records = fit(d)
        params.append(theta)
        table.extend(records)
        print("locked", d, theta.tolist(), flush=True)
    save(
        "parameters",
        theta=params,
        days=DAYS,
        methods=METHODS,
        coverage=bool(min(gate["days"]) >= 5),
    )
    pd.DataFrame(table).to_csv(OUT / "training.csv", index=False)


if __name__ == "__main__":
    main()
