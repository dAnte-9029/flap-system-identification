"""Independent stepwise execution, grid selection and date-weighted audit."""
import json
from itertools import product
import numpy as np
import pandas as pd
from e41_replay import DAYS, OUT, E37, same, read, load
from e41_fit import stop, GRID, calibration
from e38_plan import baseline, TARGET
from e38_replay import get
from e40_fit import training
from e39_lock import inputs

errors = []
goal = np.column_stack([np.arange(1, 22), np.arange(9, 30)]).flatten()
eps = 1e-9


def close(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    np.testing.assert_allclose(a, b, rtol=0, atol=eps, equal_nan=False)
    errors.append(float(np.max(abs(a - b))))


def examples():
    n = np.zeros((42, 6, 15, 2))
    obs = np.zeros((42, 15, 2))
    zero = np.zeros((1, 3))
    same(stop(n, obs, zero)[0], np.full((1, 42), 5))
    obs[:, 3, 0] = goal
    same(stop(n, obs, zero)[0], np.zeros((1, 42)))
    same(GRID, np.array(list(product(range(-2, 3), repeat=3))))


def independent(n, z, b, theta, include_b):
    chosen = np.full((len(theta), 42), 10)
    loss = np.zeros_like(chosen, float)
    base = b - b % 6
    bank = n[base[:, None] + np.arange(6)]
    obs = z[base + 5]
    for r in range(5, 10):
        j = r - 2
        path = n[base + r - 5]
        dy = obs[:, j, 0] - path[:, j, 0]
        prev = obs[:, j - 2, 0] - path[:, j - 2, 0]
        mean = sum(path[:, i, 0] for i in (12, 13, 14)) / 3
        target = sum(z[base + r - 5, i, 0] for i in (12, 13, 14)) / 3 - goal
        for k, (bias, trend, roll) in enumerate(theta):
            f = dy + mean - goal + bias
            f += trend * np.minimum(1, np.maximum(-1, (dy - prev) * 0.5))
            f += roll * np.minimum(
                1, np.maximum(-1, (obs[:, j, 1] - path[:, j, 1]) / 10)
            )
            chosen[k, (chosen[k] == 10) & (f >= 0)] = r
            loss[k] += (f - target) ** 2
        masked = obs.copy()
        masked[:, j + 1 :] = np.nan
        replay = stop(bank, masked, theta)[0] + 5
        same(np.minimum(replay, r + 1), np.minimum(chosen, r + 1))
    if include_b:
        chosen = np.vstack((5 + b % 6, chosen))
    leaf = base + chosen - 5
    run = np.zeros_like(leaf)
    w = np.zeros_like(leaf, bool)
    for j in range(3, 15):
        ok = (abs(z[leaf, j, 0] - goal) <= 2) & (abs(z[leaf, j, 1]) <= 10)
        run = np.where(ok, run + 1, 0)
        w |= run >= 3
    return chosen, run >= 3, w, loss.mean(1) / 5


def select(s, mse):
    ordered = sorted(
        range(125),
        key=lambda i: (
            sum(v * v for v in GRID[i]),
            abs(GRID[i, 1]) + abs(GRID[i, 2]),
            *GRID[i],
        ),
    )
    allowed = [i for i in ordered if not GRID[i, 1:].any()]

    def winner(rows, v):
        opt = max(v[i] for i in rows)
        return next(i for i in rows if opt - v[i] <= eps)

    return [ordered[0], winner(allowed, s), winner(ordered, -mse), winner(ordered, s)]


def verify_training(theta):
    df, t, events = load("data")
    with np.load(E37 / "data.npz") as data:
        day = data["day"]
        windows = data["t"]
        full = data["full"]
    for fold, d in enumerate(DAYS):
        f = read(f"replay{d}")
        g = read(f"grid{d}")
        fit = load(f"fit{d}")
        same(fit["train"], df.index[df.day != d])
        assert 26 not in set(df.fid) and 14 in set(df.loc[fit["train"], "day"])
        rows, e = calibration(d)
        same(rows, np.flatnonzero(full & (day != d)))
        same(g["rows"], rows[f["keep"]])
        same(g["day"], day[g["rows"]])
        assert d not in g["day"] and 14 not in g["day"]
        # Outer outcomes are not arguments of candidate generation, B or selection.
        masked = windows.copy()
        masked[day == d, 6:] = np.nan
        same(masked[rows], windows[rows])
        same(masked[rows, :6], t[f["idx"], :6])
        same(events.loc[f["origin"], "day"], day[rows])
        assert np.isin(f["triple"][f["keep"]], fit["train"]).all()
        assert np.isin(f["witness"][f["keep"], ..., 0], fit["train"]).all()
        paths = f["paths"][f["keep"]]
        n = np.rad2deg(paths[..., [4, 0]]) * f["sign"][f["keep"], None, None, None]
        same(n, f["n"])
        for h in np.unique(g["day"]):
            altered = e.copy()
            altered[day[rows] == h] = np.nan
            idx, err, p = training(altered, day[rows], h)
            same(rows[idx], np.flatnonzero(full & (day != d) & (day != h)))
            same(err, e[idx])
            assert set(day[rows[idx]]) == set(DAYS) - {d, h}
            for k in set(day[rows[idx]]):
                close(p[day[rows[idx]] == k].sum(), 0.2)
            for i in np.flatnonzero(g["day"] == h):
                same(baseline(n[i], err, p, TARGET).flatten(), g["b"][i])
        own = np.flatnonzero(rows == g["rows"][0]).item()
        r, y, _, loss = independent(n[0], n[0] + e[own], g["b"][0], GRID, False)
        same(r, g["exits"][0] + 5)
        same(y, g["y"][0])
        close(loss, g["loss"][0])
        weights = np.array([1 / sum(g["day"] == h) for h in g["day"]]) / len(
            set(g["day"])
        )
        s = weights @ g["y"].mean(2)
        mse = weights @ g["loss"]
        close(s, g["s"])
        close(mse, g["mse"])
        win = select(s, mse)
        same(win, g["chosen"])
        same(GRID[win], theta[fold])
        print("verified training", d, flush=True)


def table(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


def audit(mode, theta, day, policy, y, fact, raw):
    ref = read(mode)
    n = get("common")["n"]
    seeds = [0] if mode == "N" else [1, 2, 3]
    rows = []
    for i, d in enumerate(day):
        b = policy["b"][i]
        params = theta[list(DAYS).index(d)]
        for j, m in enumerate(seeds):
            z = raw[i, m]
            if mode != "raw":
                z = z + (y[i] - fact[i, m])
            r, hit, w, mse = independent(n[i], z, b, params, True)
            same(r, ref["r"][i, j])
            same(hit, ref["y"][i, j])
            same(w, ref["w"][i, j])
            close(mse, ref["mse"][i, j])
            for k in range(4):
                for l in range(k):
                    if np.array_equal(params[k], params[l]):
                        same(r[k + 1], r[l + 1])
                        same(hit[k + 1], hit[l + 1])
            rec = dict(day=d)
            for k, name in enumerate("BZIFD"):
                rec[name + "_S"] = hit[k].mean()
                rec[name + "_J"] = w[k].reshape(21, 2).all(1).mean()
                if k:
                    rec[name + "_MSE"] = mse[k - 1]
                if k < 4:
                    rec["gain_" + name] = (hit[4] & ~hit[k]).mean()
                    rec["loss_" + name] = (hit[k] & ~hit[4]).mean()
                    rec["change_" + name] = (r[4] != r[k]).mean()
            rows.append(rec)
    a = pd.DataFrame(rows).groupby("day").mean()

    def check(x, ref):
        best = "B" if x.B_S >= x.Z_S else "Z"
        close(x.values, ref[x.index].values)
        close(
            [x.D_S - max(x.B_S, x.Z_S), x.D_S - x.I_S, x.D_S - x.F_S],
            ref[["G", "D_I", "D_F"]].values,
        )
        assert best == ref.best or abs(x.B_S - x.Z_S) < eps
        close(x["gain_" + best] - x["loss_" + best], ref.G)

    s = table("summary").set_index("stream").loc[mode]
    check(a.mean(), s)
    daily = table("daily").set_index(["stream", "day"]).loc[mode]
    leave = table("deletions").set_index(["stream", "removed"]).loc[mode]
    for d in DAYS:
        check(a.loc[d], daily.loc[d])
        check(a.drop(d).mean(), leave.loc[d])
    if mode == "N":
        old = pd.read_csv(OUT.parent / "diagnostics_e39/summary.csv").set_index(
            "scoring"
        )
        close(s.B_S, old.at["offset", "NNN_B"])
    else:
        old = (
            pd.read_csv(OUT.parent / "diagnostics_e38/summary.csv")
            .set_index("scoring")
            .loc[mode]
        )
        for k in "BZ":
            close([s[k + "_S"], s[k + "_J"]], [old[k + "_S"], old[k + "_dualW"]])
    return {
        key: dict(
            value=float(s[key]),
            positive=int(sum(daily[key] > eps)),
            minimum=float(leave[key].min()),
            passed=bool(
                (s[key] >= 0.01 if key == "G" else s[key] > eps)
                and sum(daily[key] > eps) >= 5
                and leave[key].min() > eps
            ),
        )
        for key in ["G", "D_I", "D_F"]
    }


def main():
    examples()
    params = read("parameters")
    theta = params["theta"]
    verify_training(theta)
    data = inputs()
    tests = {m: audit(m, theta, *data) for m in ("offset", "raw", "N")}
    p = tests["offset"]
    s = table("summary").set_index("stream").loc["offset"]
    raw = tests["raw"]["G"]["value"] > eps
    dual = s.D_J >= s.B_J - eps
    primary = p["G"]["passed"]
    upgrade = bool(params["coverage"] and primary and raw and dual)
    if not params["coverage"]:
        route = "coverage"
    elif upgrade:
        route = "freeze_D" if p["D_I"]["passed"] else "bias"
    elif primary:
        route = "offset_dependency" if not raw else "dual_constraint"
    else:
        route = "robust_exit" if tests["N"]["G"]["passed"] else "one_correction"
    decision = dict(
        coverage=bool(params["coverage"]),
        primary=primary,
        raw_positive=bool(raw),
        dual_ok=bool(dual),
        upgrade=upgrade,
        route=route,
        offset=p,
        raw_G=tests["raw"]["G"],
        N_G=tests["N"]["G"],
    )
    result = dict(
        training_grid_origins=7,
        training_branch_rules=7 * 42 * 125,
        masked_outer=True,
        masked_B_day=True,
        masked_future=True,
        zero_and_forced=True,
        discrete_mismatches=0,
        max_abs=max(errors),
        tolerance=eps,
        native_atol_rtol=1e-5,
        branch_cells_per_method=dict(offset=18018, raw=18018, N=6006),
    )
    for key, val in [("verification", result), ("decision", decision)]:
        print(val)
        (OUT / (key + ".json")).write_text(json.dumps(val, indent=2) + "\n")


if __name__ == "__main__":
    main()
