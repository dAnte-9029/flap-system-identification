"""Separate time loop, date/identity checks, matrix reconstruction and decision."""
import json
import numpy as np
import pandas as pd
from e40_fit import LOCAL, OUT, DAYS, FIELDS, cache, same, read, get, training
from e40_score import main_pairs

errors = []
goals = np.array([[m - 4, m + 4] for m in range(5, 26)]).flatten()


def close(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    np.testing.assert_allclose(x, y, atol=1e-9, rtol=0, equal_nan=False)
    errors.append(float(np.max(abs(x - y))))


def examples():
    for n in [1, 2]:
        g = 1 - 2 * np.eye(n)
        scores = np.stack([g > 0, g < 0], axis=-1)[:, :, None, :]
        v = main_pairs(scores, np.arange(n))
        h, x = [v[k][0] - v[k][1] for k in ("H", "X")]
        same([h, x, x - h], [-1, 0, 1] if n == 2 else [-1, -1, 0])


def scan(n, policy, i, res):
    b = policy["b"][i]
    base = b - b % 6
    chosen = np.full((len(res), 42), 10)
    for r in range(5, 10):
        step = r - 2
        candidate = n[base + r - 5]
        observed = n[base + 5, step, 0] + res[:, step, 0, None]
        progress = (
            observed
            - candidate[:, step, 0]
            + sum(candidate[:, j, 0] for j in (12, 13, 14)) / 3
            - goals
        )
        k = policy["kind"][i, :, r - 5]
        stop = (k == 1) | ((k == 2) & (progress >= policy["theta"][i, :, r - 5]))
        chosen[(chosen == 10) & stop] = r
    outcomes = []
    for leaf in (base + chosen - 5, b):
        ok = np.ones(chosen.shape, bool)
        for j in (12, 13, 14):
            yaw = n[leaf, j, 0] + res[:, j, 0, None]
            roll = n[leaf, j, 1] + res[:, j, 1, None]
            ok &= (abs(yaw - goals) <= 2) & (abs(roll) <= 10)
        outcomes.append(ok)
    return chosen - 5, np.stack(outcomes, -1)


def rates(hits):
    return hits.reshape(-1, 2).sum(0) / float(hits.size // 2)


def verify(d, a, c, prior):
    loc = np.flatnonzero(c["day"] == d)
    rows = np.flatnonzero((a["day"] == d) & a["full"])
    fact = read(f"facts{d}")
    same(rows, fact["rows"])
    data = cache(f"main{d}")
    same(rows, data["rows"])
    residual = np.rad2deg(a["t"][rows, 6:, :5][..., [4, 0]]) - np.rad2deg(
        fact["paths"][:, 0][..., [4, 0]]
    )
    residual *= a["sign"][rows, None, None]
    same(residual, data["residual"])
    order = [list(a["origin"][rows]).index(x) for x in c["origin"][loc]]
    same(order, data["idx"])
    six = get(f"policy{d}")
    same(six["origin"], prior["origin"][loc])
    for i, j in enumerate(loc):
        r, y = scan(c["n"][j], six, i, residual)
        same(r, data["stops"][i])
        same(y, data["hits"][i])
        same(r[order[i]] + 5, prior["offset"][j, 0])
        same(5 + six["b"][i] % 6, prior["B"][j])
    matrix = data["hits"].mean(2)
    h = np.mean([matrix[i, j] for i, j in enumerate(order)], 0)
    x = np.mean([matrix[:, j].mean(0) for j in order], 0)
    f6 = matrix.mean(0).mean(0)
    if d == 11:
        same(x, h)
    cal = read(f"cal{d}")
    days = a["day"][cal["rows"]]
    inner = sorted(set(DAYS) - {d})
    same(sorted(cal["rows"]), np.flatnonzero(a["full"] & (a["day"] != d)))
    stored = cache(f"matrix{d}")
    same(stored["days"], inner)
    outer = []
    grid = np.empty((6, 6, 2))
    for j, held in enumerate(inner):
        key = f"five{d}_{held}"
        policy = cache(key)
        seen = policy["train"]
        test = cal["rows"][days == held]
        assert (
            not set(seen) & set(test)
            and not set(rows) & set(seen)
            and not set(rows) & set(test)
        )
        assert set(a["day"][seen]) == set(inner) - {held}
        same(seen, cal["rows"][days != held])
        w = np.array([0.2 / sum(days == v) for v in days[days != held]])
        close(w, policy["p"])
        # Substituting all held rows must leave every solver input identical.
        # No second solve: the original budget is exactly 858 calls.
        altered = cal["residual"].copy()
        altered[days == held] = np.nan
        idx, e, p = training(altered, days, held)
        same(cal["rows"][idx], seen)
        same(e, cal["residual"][days != held])
        same(p, policy["p"])
        locked = [policy[k].copy() for k in FIELDS]
        score = cache(f"inner{d}_{held}")
        r, y = scan(c["n"][loc[0]], policy, 0, cal["residual"][days == held])
        same(r, score["stops"][0, days == held])
        same(y, score["hits"][0, days == held])
        scan(c["n"][loc[0]], policy, 0, np.zeros_like(altered[days == held]))
        for k, v in zip(FIELDS, locked):
            same(policy[k], v)
        for k, v in enumerate(inner):
            grid[j, k] = rates(score["hits"][:, days == v])
        outer.append(rates(score["outer_hits"]))
    close(grid, stored["T"])
    close(outer, stored["F5"])
    i5 = np.mean([np.delete(grid[:, k], k, axis=0).mean(0) for k in range(6)], 0)
    v5 = np.diagonal(grid).mean(1)
    f5 = np.mean(outer, 0)
    orig = np.array([np.mean(six[k]) for k in "AB"])
    v = dict(
        cal=orig,
        H=h,
        X=x,
        F6=f6,
        I5=i5,
        V5=v5,
        F5=f5,
        L_pair=x - h,
        L_pool=f6 - x,
        L_day=v5 - f5,
        L_reuse=i5 - v5,
        size_cal=orig - i5,
        size_outer=f5 - f6,
        L_size=orig - i5 + f5 - f6,
        gap=orig - h,
    )
    return {k: np.append(u, u[0] - u[1]) for k, u in v.items()}


def main():
    examples()
    a = read("data")
    c = get("common")
    with np.load(LOCAL.with_name("fwav00-e39") / "decisions.npz") as f:
        prior = {k: f[k] for k in ("origin", "offset", "B")}
    val = {d: verify(d, a, c, prior) for d in DAYS}
    counts = np.array([sum(c["day"] == d) for d in DAYS])
    full = np.array([sum(a["full"] & (a["day"] == d)) for d in DAYS])
    same([counts @ full, counts @ counts, counts.sum()], [6716, 4257, 143])
    daily = pd.read_csv(OUT / "daily.csv").set_index(["day", "metric"])
    deleted = pd.read_csv(
        OUT / "deletions.csv", float_precision="round_trip"
    ).set_index(["removed", "metric"])
    summary = pd.read_csv(OUT / "summary.csv", float_precision="round_trip").set_index(
        "metric"
    )
    for key in summary.index:
        array = np.stack([val[d][key] for d in DAYS])
        close(array.mean(0), summary.loc[key])
        for i, d in enumerate(DAYS):
            close(array[i], daily.loc[(d, key)])
            close((array.sum(0) - array[i]) / 6, deleted.loc[(d, key)])
    for frame in [summary, *[f.loc[d] for f in (daily, deleted) for d in DAYS]]:
        close(
            frame.loc["gap"],
            frame.loc[["L_pair", "L_day", "L_pool", "L_size", "L_reuse"]].sum(),
        )
    old = OUT.parent / "diagnostics_e39"
    e39 = pd.read_csv(old / "offset_daily.csv").set_index("day")
    e38 = (
        pd.read_csv(OUT.parent / "diagnostics_e38/daily.csv")
        .query("scoring=='offset'")
        .set_index("day")
    )
    for d in DAYS:
        close(val[d]["cal"], e38.loc[d, ["cal_A", "cal_B", "cal_G"]])
        close(val[d]["H"], e39.loc[d, ["NNN_A", "NNN_B", "G_NNN"]])
        close([val[d]["cal"][2], val[d]["gap"][2]], e39.loc[d, ["G_cal", "C"]])
    oldrow = pd.read_csv(old / "summary.csv").set_index("scoring").loc["offset"]
    close(summary.loc[["cal", "H", "gap"], "G"], oldrow[["G_cal", "G_NNN", "C"]])
    result = dict(
        max_abs=max(errors),
        tolerance=1e-9,
        discrete_mismatches=0,
        main_cells=6716 * 42,
        common_cells=4257 * 42,
        diagonal_cells=143 * 42,
        inner_holdouts=42,
        solves=858,
        heldout_input_mask=True,
        examples=["singleton", "two_opposite"],
    )
    decision = {}
    for key in ("L_pair", "L_reuse"):
        days = [d for d in DAYS if d != 11 or key == "L_reuse"]
        pos = sum(val[d][key][2] > 1e-9 for d in days)
        minimum = deleted.xs(key, level=1).G.min()
        decision[key] = dict(
            positive=int(pos),
            eligible=len(days),
            min_deleted=float(minimum),
            passed=bool(summary.at[key, "G"] >= 0.01 and pos >= 5 and minimum > 1e-9),
        )
    pair, reuse = [decision[k]["passed"] for k in ("L_pair", "L_reuse")]
    if pair:
        route = "conditional" if reuse else "observable_context"
    elif reuse:
        route = "shared_stopping"
    else:
        route = (
            "error_library"
            if summary.loc[["L_day", "L_pool", "L_size"], "G"].max() >= 0.01
            else "correction"
        )
    decision["route"] = route
    for name, obj in [("verification", result), ("decision", decision)]:
        print(obj)
        (OUT / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    main()
