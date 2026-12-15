"""Audit donor witnesses, gated observation access and independent scenario minimization."""
import json
import pandas as pd
import numpy as np
from e21_support import LIMIT
from e21_models import valid
from e27_solve import load, T, DAYS, EPS
from e30_eval import dataset, schedule, FLAGS, LOCAL, E28, OUT, OLD, read, equal


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-9, rtol=0, equal_nan=False)


def witnesses(t):
    # Check one recorded donor per required step directly against the native grid.
    df = load("data")[0]
    count = 0
    for day in DAYS:
        fit = load(f"fit{day}")
        lo, hi = fit["bounds"]
        rows = pd.read_pickle(LOCAL / f"paths{day}.pkl")
        train = set(fit["train"])
        for r in rows.itertuples():
            base = t[r.idx, 5, 5:]
            path = r.path
            assert len(path) == 10 and all(map(valid, path))
            assert ((path[:, :4] >= lo) & (path[:, :4] <= hi)).all()
            now = base.copy()
            now[0] *= 0.5
            last = base.copy()
            last[0] *= [0, 0.5, 0, 1][r.leaf - 4]
            for j, ids in enumerate(r.donors, 6):
                idx, k = ids[0]
                assert (
                    idx in train
                    and df.at[idx, "mode"] == 3
                    and df.at[idx, "day"] != day
                )
                a = t[idx]
                ref = np.r_[
                    a[5 + k, :4],
                    (a[k + 5] - a[k + 3])[[0, 4]],
                    a[5 + k, 5:],
                    a[4 + k, 5:],
                ]
                q = np.r_[
                    path[j - 1, :4], (path[j - 1] - path[j - 3])[[0, 4]], now, last
                ]
                assert (abs(ref - q) <= LIMIT).all()
                count += 1
                last = now
    assert count == 2352 * 4
    return count


def independent_model(day, t, x):
    r = x[x.day != day]
    cal = read(OLD / f"cal{day}.npz")
    m = read(E28 / f"fit{day}.npz")
    equal(r.index, cal["origin"])
    e = np.degrees(t[r.idx, 6:, 4] - cal["paths"][:, :, 4]) * r.sign.values[:, None]
    samples = e[:, 9, None] - np.c_[np.zeros(len(r)), e[:, 1], e[:, 4]]
    mu = np.mean([samples[r.day == d].mean(0) for d in DAYS if d != day], axis=0)
    locked = read(LOCAL / f"u{day}.npz")
    close(mu, locked["mu"])
    for key in ["p", "xi", "roll"]:
        equal(m[key], locked[key])
    return locked


def scenario(model, n, visible, step):
    # Re-evaluate the full expectation per leaf, including paired roll errors.
    costs = []
    for leaf, path in enumerate(n):
        shift = model["mu"][{None: 0, 1: 1, 4: 2}[step]]
        if step is not None:
            shift += visible[leaf, step, 0] - path[step, 0]
        yaw = path[9, 0] + shift + model["xi"]
        roll = np.abs(path[9, 1] + model["roll"]) * 0.25
        costs.append(((np.abs(T[:, None] - yaw) + roll) * model["p"]).sum(1))
    return np.stack(costs, axis=1)


def choose(cost, default, allow):
    feasible = np.where(allow, cost, np.inf)
    mask = feasible <= np.min(feasible, axis=1, keepdims=True) + EPS
    return np.where(mask[np.arange(len(T)), default], default, mask.argmax(1))


def verify_gate(u, n, obs, default, expected):
    for index, (early, late, tail) in enumerate(FLAGS):
        middle = expected[1 if early and not tail else 0] % 4
        allowed = set()
        if early:
            allowed.update(
                (1, int(k))
                for k in (np.unique(middle) if tail else np.unique(default // 2) * 2)
            )
        if late:
            allowed.update((4, int(k)) for k in np.unique(middle))
        masked = np.full((8, 10), np.nan)
        for step, h in allowed:
            masked[h, step] = obs[h, step, 0]

        def release(step, h):
            assert (step, h) in allowed
            return masked[h, step]

        equal(schedule(u, n, default, release, early, late, tail), expected[index])
        if late:
            altered = schedule(
                u,
                n,
                default,
                lambda step, h: release(step, h) + (100 if step == 4 else 0),
                early,
                late,
            )
            equal(altered % 4, middle)
            equal(
                schedule(u, n, default, release, early, late, repeat=True),
                expected[int(early)],
            )


def verify():
    t, x, p, z, f, y, idx, all_z = dataset()
    checks = witnesses(t)
    models = {d: independent_model(d, t, x) for d in DAYS}
    saved = read(LOCAL / "actions.npz")
    score = read(LOCAL / "scores.npz")
    equal(saved["origin"], p["origin"][idx])
    equal(saved["old"], read(E28 / "choices.npz")["actions"][[2, 3]])
    days = p["day"][idx]
    old_days = p["day"]
    oldk = np.stack(
        [score["oldk"][:, :, old_days == d].mean((1, 2, 3)) for d in DAYS]
    ).mean(0)
    close(oldk, [0.9854596971, 0.9083175245])
    paid = np.empty_like(score["paid"])
    k, j = paid.copy(), paid.copy()
    oracle = np.empty_like(score["V"])
    target = np.arange(len(T))
    for i, row in enumerate(idx):
        u = models[days[i]]
        n = all_z[0, i]
        default = p["leaf"][row]
        allowed = np.arange(8) % 4 // 2 == default[:, None] // 2
        start = scenario(u, n, None, None)
        o = choose(start, default, allowed)
        for s in range(3):
            obs = all_z[1 + s, i] - f[1 + s, row] + y[row]
            early = scenario(u, n, obs, 1)
            late = scenario(u, n, obs, 4)
            e = choose(early, default, allowed)
            fixed_o = np.arange(8) % 4 == o[:, None] % 4
            fixed_e = np.arange(8) % 4 == e[:, None] % 4
            l = choose(late, default, fixed_o)
            b = choose(late, default, fixed_e)
            et = choose(early, default, fixed_o)
            action = np.array([o, e, l, b, et])
            equal(action, saved["actions"][:, s, i])
            verify_gate(u, n, obs, default, action)
            for a, ref in [(start, o), (early, e)]:
                equal(choose(a, default, np.arange(8) % 4 == ref[:, None] % 4), ref)
            end = obs[:, 9]
            cost = np.abs(T[:, None] - end[:, 0]) + 0.25 * np.abs(end[:, 1])
            all_actions = np.vstack([action, saved["old"][1, s, row]])
            paid[:, s, i] = cost[target, all_actions]
            best = np.min(np.where(allowed, cost, np.inf), axis=1)
            k[:, s, i] = paid[:, s, i] - best
            j[:, s, i] = paid[:, s, i] - cost.min(1)
            oracle[s, i] = np.min(np.where(fixed_e, cost, np.inf), axis=1) - best
            for key, val in [("yaw", end[:, 0]), ("roll", abs(end[:, 1]) / 4)]:
                close(abs(val[e] - val[(e + 4) % 8]), score[key][s, i])
        for slot, step in enumerate([1, 4]):
            pred = (
                f[0, row, 9, 0]
                + y[row, step, 0]
                - f[0, row, step, 0]
                + u["mu"][slot + 1]
            )
            close((pred - y[row, 9, 0]) ** 2, score["fact"][i, slot])
    close(paid, score["paid"])
    close(k, score["K"])
    close(j, score["J"])
    close(oracle, score["middle"])
    v = k[1] - oracle
    close(v, score["V"])
    assert np.all(k[1] - k[3] <= v + EPS)
    weight = np.array([1 / (len(set(days)) * sum(days == d)) for d in days])

    def avg(a):
        return a.mean(axis=(-3, -1)) @ weight

    table = pd.read_csv(OUT / "summary.csv")
    for col, a in [("K", k), ("J", j), ("paid", paid), ("above", k > 1)]:
        close(table[col], avg(a))
    report = json.loads((OUT / "decision.json").read_text())
    stronger = min(avg(k[1]), avg(k[2]))
    gain = stronger - avg(k[3])
    ceiling = stronger - avg(oracle)
    diff = paid[1] - paid[3]
    close(avg(paid[5] - paid[1]), avg(k[5] - k[1]))
    for name, value in dict(
        delta=gain,
        delta_max=ceiling,
        gap=avg(k[3] - oracle),
        V=avg(v),
        correct_gain=avg(diff.clip(min=0)),
        wrong_gain=avg(diff.clip(max=0)),
        correct_weight=avg(diff > EPS),
        wrong_weight=avg(diff < -EPS),
        fact_rmse=np.sqrt(weight @ score["fact"]),
    ).items():
        close(report[name], value)
    daily = pd.read_csv(OUT / "daily.csv")
    seeds = pd.read_csv(OUT / "seeds.csv")
    for key, left, right in [
        ("E_B", 1, 3),
        ("L_B", 2, 3),
        ("tail_L", 4, 2),
        ("E_L", 1, 2),
    ]:
        g = k[left] - k[right]
        daily_g = np.array([g[:, days == d].mean() for d in daily.day])
        close(daily[key], daily_g)
        close(seeds[key], g.mean(-1) @ weight)
        comp = report["comparisons"][key]
        close(comp["without_best"], np.delete(daily_g, daily_g.argmax()).mean())
        close(comp["without11"], daily_g[daily.day != 11].mean())
    assert gain < 0.1 and avg(k[1] - k[2]) < 0.1 and ceiling >= max(0.1, stronger * 0.1)
    assert report["route"] == "late_cost_difference" and not report["passed"]
    audit = dict(
        old_K=oldk.tolist(),
        donor_checks=checks,
        actions_checked=saved["actions"].size,
        mismatches=0,
        delta=gain,
        V=avg(v),
        delta_max=ceiling,
        max_cost_error=float(abs(paid - score["paid"]).max()),
        checks=[
            "calibration",
            "E28_U0_U",
            "masked_windows",
            "late_perturbation",
            "same_center",
            "five_schedules",
            "paid_K_J",
            "oracle_middle",
            "contributions",
            "F",
            "route",
        ],
    )
    (OUT / "verification.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit)


if __name__ == "__main__":
    verify()
