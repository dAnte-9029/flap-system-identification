"""Check by dummy-variable regression and day-by-day paired loss integration."""
import json
import numpy as np
import pandas as pd
from e27_solve import metadata, load, ROOT
from e27_evaluate import inputs
from e28_fit import OLD, LOCAL, OUT, DAYS
from e28_eval import policy
from e25_design import close


def group(x):
    return 2 * int(x[0] >= -1e-9) + int(x[1] >= -1e-9)


def dummy(x, w, day, test):
    h = np.array(list(map(group, x)))
    matrix = np.column_stack([np.eye(4)[h], x])
    mult = np.array([1 / np.sqrt(sum(day == d)) for d in day])
    coef, _, rank, _ = np.linalg.lstsq(matrix * mult[:, None], w * mult, rcond=1e-12)
    assert rank == 6
    return np.column_stack([np.eye(4)[list(map(group, test))], test]) @ coef, coef


def verify_calibration():
    df, t, x, sub = metadata()
    fits = {}
    errs = []
    for d in DAYS:
        rows = x[x.day != d]
        with np.load(LOCAL / f"fit{d}.npz") as frozen:
            m = dict(frozen)
        fits[d] = m
        dates = rows.day.values
        assert rows.idx.isin(load(f"fit{d}")["train"]).all()
        np.testing.assert_array_equal(m["days"], dates)
        with np.load(OLD / f"cal{d}.npz") as cal:
            for key, value in [("origin", rows.index), ("idx", rows.idx)]:
                np.testing.assert_array_equal(m[key], value)
                np.testing.assert_array_equal(cal[key], value)
            e = (
                np.degrees((t[rows.idx, 6:, :5] - cal["paths"])[:, :, [4, 0]])
                * rows.sign.values[:, None, None]
            )
        a = e[:, 1]
        w = e[:, -1, 0] - a[:, 0]
        close(a, m["x"])
        close(w, m["w"])
        close(e[:, -1, 1], m["roll"])
        p = np.array([1 / (6 * sum(dates == day)) for day in dates])
        close(p, m["p"])
        close([p @ w, p @ a[:, 0]], [m["U"], m["ubar"]])
        fitted, beta = dummy(a, w, dates, a)
        close(beta[4:], m["beta"])
        h = np.array(list(map(group, a)))
        for k in range(4):
            mask = h == k
            close(m["baseline"][k], np.average(w[mask], weights=p[mask]))
            close(m["center"][k], np.average(a[mask], weights=p[mask], axis=0))
        stored = m["baseline"][h] + (a - m["center"][h]) @ m["beta"]
        close(fitted, stored)
        errs.append(abs(fitted - stored).max())
        eta = np.empty_like(w)
        for day in set(dates):
            use = dates != day
            assert len(set(dates[use])) == 5 and not set(dates[use]) & {d, day}
            pred, _ = dummy(a[use], w[use], dates[use], a[~use])
            eta[~use] = w[~use] - pred
        close(eta, m["eta"])
        close(eta - p @ eta, m["xi"])
        close(p @ m["xi"], 0)
    return fits, float(max(errs))


def corrections(m, x):
    k = group(x)
    return np.array(
        [m["U"], m["baseline"][k], m["baseline"][k] + m["beta"] @ (x - m["center"][k])]
    )


def main():
    fits, err = verify_calibration()
    sub, trees, _, z, f, y = inputs()
    targets = np.linspace(0, 30, 121)
    with np.load(LOCAL / "choices.npz") as frozen:
        leaves = frozen["actions"]
        points = frozen["b"]
        penalties = frozen["penalty"]
        assert not frozen["fallback"].any()
    assert leaves.shape == (6, 3, 147, 121)
    with np.load(LOCAL / "prefix.npz") as fixed:
        for k, v in [
            ("origin", sub.index),
            ("idx", sub.idx),
            ("day", sub.day),
            ("fid", sub.fid),
            ("sign", sub.sign),
        ]:
            np.testing.assert_array_equal(fixed[k], v)
        np.testing.assert_array_equal(fixed["prefix"], trees[:, 0] // 16)
        np.testing.assert_array_equal(fixed["leaf"], leaves[0, 0])
    with np.load(OLD / "evaluation.npz") as old:
        np.testing.assert_array_equal(
            old["actions"][1:, :, :2], leaves[:2].transpose(1, 2, 0, 3)
        )
    J = np.zeros_like(leaves, float)
    K = np.zeros_like(leaves, float)
    oracle = np.empty_like(J[0])
    mse = np.empty_like(J[:3])
    fact = []
    for i, d in enumerate(sub.day):
        m = fits[d]
        resid = y[i] - f[0, i]
        fact.append((resid[9, 0] - resid[1, 0] - corrections(m, resid[1])) ** 2)
        for s in range(3):
            path = y[i] + (z[s + 1, i] - f[s + 1, i])
            actual = abs(path[:, 9, 0, None] - targets) + 0.25 * abs(
                path[:, 9, 1, None]
            )
            actions = leaves[:, s, i]
            paid = actual[actions, np.arange(121)]
            J[:, s, i] = paid - actual.min(0)
            for prefix in (0, 1):
                at = np.flatnonzero(trees[i, 0] // 16 == prefix)
                if not len(at):
                    continue
                first = 2 * prefix
                pair = slice(first, first + 2)
                target = targets[at]
                default = actions[0, at] - first
                n = z[0, i, pair]
                masked = np.full_like(path, np.nan)
                masked[first, :2] = path[first, :2]
                visible = masked[first, 1]
                # Re-query without any future, opposite prefix, or model identifiers.
                stripped = {
                    k: m[k]
                    for k in [
                        "U",
                        "ubar",
                        "baseline",
                        "center",
                        "beta",
                        "seen",
                        "xi",
                        "roll",
                        "p",
                    ]
                }
                got = policy(stripped, n, visible, target, default)[0]
                np.testing.assert_array_equal(got + first, actions[2:, at])
                x = visible - n[0, 1]
                g = corrections(m, x)
                rem = n[:, 9, 0] - n[:, 1, 0] + g[:, None]
                close(rem + visible[0], n[:, 9, 0] + x[0] + g[:, None])
                close(
                    points[:, s, i][:, at, :], np.repeat(rem[:, None], len(at), axis=1)
                )
                observed = path[pair, 9, 0] - visible[0]
                mse[:, s, i][:, at] = np.mean((rem - observed) ** 2, 1)[:, None]
                shifts = np.r_[m["ubar"] + m["U"], x[0] + g]
                # Integrate scenario-wise cost differences, averaging six dates last.
                gaps = []
                roll_gaps = []
                for day in np.unique(m["days"]):
                    ix = m["days"] == day

                    def cost(k):
                        roll = abs(n[k, 9, 1] + m["roll"][ix]) * 0.25
                        yaw = n[k, 9, 0] + m["xi"][ix, None, None] + shifts[:, None]
                        return abs(yaw - target) + roll[:, None, None], roll

                    a, ar = cost(0)
                    b, br = cost(1)
                    gaps.append((b - a).mean(0))
                    roll_gaps.append((br - ar).mean())
                diff = np.mean(gaps, axis=0)

                def picked(v):
                    return np.where(abs(v) <= 1e-9, default, (v < 0).astype(int))

                np.testing.assert_array_equal(picked(diff) + first, actions[2:, at])
                close(
                    penalties[s, i, at, 1] - penalties[s, i, at, 0], np.mean(roll_gaps)
                )
                yawcost = abs(path[pair, 9, 0, None] - target)
                ideal = picked(yawcost[1] - yawcost[0] + np.mean(roll_gaps))
                floor = actual[pair][:, at].min(0)
                oracle[s, i, at] = actual[first + ideal, at] - floor
                K[:, s, i][:, at] = paid[:, at] - floor
    kept = [0, 2, 3, 4, 5]
    with np.load(LOCAL / "scores.npz") as scores:
        close(scores["K"], K[kept])
        close(scores["J"], J)
        close(scores["facts"], np.array(fact).T)
        close(scores["mse"], mse)
        close(scores["kpsi"], oracle)
        for j in kept:
            close(J[j] - K[j], scores["common"])
    weights = np.array([1 / (7 * sum(sub.day == d)) for d in sub.day])

    def total(a):
        return float(weights @ a.mean((0, 2)))

    delta = K[3] - K[5]
    dec = json.loads((OUT / "decision.json").read_text())
    close(total(delta), dec["delta"])
    close(total(oracle), dec["Kpsi"])
    close(total(K[2] - K[3]), dec["update"])
    close(total(K[3] - K[4]), dec["sign_gain"])
    close(total(K[4] - K[5]), dec["magnitude_gain"])
    summary = pd.read_csv(OUT / "summary.csv")
    for k, r in enumerate(summary.itertuples()):
        close(total(J[k]), r.J)
        if k != 1:
            close(total(K[k]), r.K)
        if k >= 3:
            close(np.sqrt(total(mse[k - 3])), r.pair_rmse)
            close(np.sqrt(weights @ np.array(fact)[:, k - 3]), r.fact_rmse)
    switches = pd.read_csv(OUT / "switches.csv")
    for k, r in enumerate(switches.itertuples()):
        where = np.ones_like(delta, bool) if k == 0 else leaves[0] // 2 == k - 1
        change = (leaves[3] != leaves[5]) & where
        pieces = []
        for label, test in [
            ("correct", delta > 1e-9),
            ("wrong", delta < -1e-9),
            ("tie", abs(delta) <= 1e-9),
        ]:
            close(total(change & test), getattr(r, label + "_weight"))
            pieces.append(total(delta * change * test))
            close(pieces[-1], getattr(r, label + "_gain"))
        close(sum(pieces), r.delta)
    close(switches.delta.iloc[1:].sum(), total(delta))
    days = np.array([delta[:, sub.day == d].mean() for d in DAYS])
    seeds = np.array([total(u[None]) for u in delta])
    close(days, pd.read_csv(OUT / "daily.csv").delta)
    close(seeds, pd.read_csv(OUT / "seeds.csv").delta)
    rest = np.delete(days, np.flatnonzero(days >= max(days) - 1e-9)[0]).mean()
    close(rest, dec["without_best"])
    close(np.delete(days, 1).mean(), dec["without11"])
    gain = total(delta)
    ref = min(total(J[0]), total(J[1]))
    passed = (
        total(K[3]) > 0
        and gain >= max(0.10, 0.1 * total(K[3]))
        and sum(days > 1e-9) >= 5
        and sum(seeds > 1e-9) >= 2
        and rest > 1e-9
        and total(J[5]) <= ref + 1e-9
    )
    stable = (
        total(mse[0]) > total(mse[2])
        and sum((mse[0] - mse[2])[:, sub.day == d].mean() > 1e-9 for d in DAYS) >= 5
    )
    magnitude = (
        total(K[4] - K[5]) >= 0.05
        and sum((K[4] - K[5])[:, sub.day == d].mean() > 1e-9 for d in DAYS) >= 5
    )
    assert (passed, stable, magnitude) == (
        dec["passed"],
        dec["prediction_stable"],
        dec["magnitude_supported"],
    )
    route = next(
        name
        for condition, name in [
            (passed, "multistage_C"),
            (
                total(K[3]) < 0.1 or (ref - total(J[3]) >= 0.1 and gain <= 1e-9),
                "multistage_U",
            ),
            (total(oracle) >= total(K[3]) / 2, "roll_penalty"),
            (stable, "cost_difference"),
            (True, "turn_history"),
        ]
        if condition
    )
    assert route == dec["route"]
    result = dict(
        outer=7,
        inner=42,
        rows=1482,
        dummy_max_error=err,
        starts=len(sub),
        cells_per_policy=delta.size,
        choice_mismatches=0,
        delta=gain,
        Kpsi=total(oracle),
        J_E0=total(J[0]),
        J_E1=total(J[1]),
        route=route,
        tolerance=1e-9,
        checks=[
            "day_exclusion",
            "centered_xi",
            "masked_choices",
            "endpoint_identity",
            "daily_cost_differences",
            "common_prefix_loss",
            "switch_contributions",
            "both_rmse",
        ],
    )
    print(result)
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
