"""Scalar scenario reference, masked replay and independent accounting for E32."""
import json
from unittest.mock import patch
import numpy as np
import pandas as pd
from e30_eval import pick
from e32_eval import (
    LOCAL,
    OUT,
    E30,
    E31,
    CAL,
    EPS,
    T,
    DAYS,
    SEEDS,
    read,
    close,
    equal,
    dataset,
    calibration,
    early,
    plan,
    late,
)


def scalar(u, inc, n, base, delta, target, default):
    # Direct E30 pick per hypothetical observation, before inspecting outcomes.
    alternatives = []
    fixed = []
    planned = []
    for h in (base, base + 1):
        leaves = np.array([h, h + 4])
        chosen = []
        for innovation in inc[:, 0]:
            shift = delta + innovation + u["mu"][2]
            chosen.append(
                pick(u, n, leaves, shift, np.array([target]), np.array([default]))[0]
            )
        equal(
            chosen,
            late(
                u,
                h,
                n[leaves, 9],
                delta + inc[:, 0],
                np.array([target]),
                np.array([default]),
            )[:, 0],
        )
        sums = {h: 0.0, h + 4: 0.0}
        value = 0.0
        for j, leaf in enumerate(chosen):

            def loss(k):
                yaw, roll = n[k, 9]
                return abs(yaw + delta + inc[j, 1] - target) + 0.25 * abs(
                    roll + u["roll"][j]
                )

            for k in leaves:
                sums[k] += u["p"][j] * loss(k)
            value += u["p"][j] * loss(leaf)
        eligible = [k for k in leaves if sums[k] <= min(sums.values()) + EPS]
        best = default if default in eligible else min(eligible)
        alternatives.append(best)
        fixed.append(sums[best])
        planned.append(value)
    hc = (
        default
        if fixed[default - base] <= min(fixed) + EPS
        else base + np.argmin(fixed)
    )
    hr = hc if planned[hc - base] <= min(planned) + EPS else base + np.argmin(planned)
    return alternatives, fixed, planned, hc, hr


def sample_check(t, x, p, z, f, y, banks, res):
    count = 0
    scenarios = 0
    error = 0.0
    for d in DAYS:
        r = x[x.day != d]
        cal = read(CAL / f"cal{d}.npz")
        raw = t[r.idx, 6:, 4] - cal["paths"][:, :, 4]
        e = np.rad2deg(raw) * r.sign.values[:, None]
        i = np.flatnonzero(p["day"] == d)[0]
        u = banks[d][1]
        n = z[0, i]
        for slot in range(4):
            inc = e[:, [4, 9]].copy()
            if slot:
                inc -= e[:, 1, None]
            close(inc, banks[d][0][int(slot > 0)])
            for j in (0, 30, 60, 90, 120):
                default = p["leaf"][i, j]
                base = default // 2 * 2
                delta = (
                    0.0
                    if not slot
                    else (
                        z[slot, i, base, 1, 0]
                        + y[i, 1, 0]
                        - f[slot, i, 1, 0]
                        - n[base, 1, 0]
                    )
                )
                a, qc, qr, hc, hr = scalar(u, inc, n, base, delta, T[j], default)
                loc = slot, i, j
                for key, v in [("a", a), ("hc", hc), ("hr", hr)]:
                    equal(res[key][loc], v)
                for key, v in [("qc", qc), ("qr", qr)]:
                    close(res[key][loc], v)
                    error = max(error, float(abs(res[key][loc] - v).max()))
                scenarios += 2 * len(inc)
                count += 1
        # Force U to return the best fixed tail for every scenario in this block.
        group = p["prefix"][i, 0]
        mask = p["prefix"][i] == group
        frozen = res["a"][0, i, mask]

        def constant(u, h, end, d1, targets, default):
            return np.broadcast_to(frozen[:, h % 2], (len(d1), len(targets)))

        with patch("e32_eval.late", constant):
            pair = 2 * group + np.array([[0, 4], [1, 5]])
            _, qc, qr, hc, hr = plan(
                banks[d][0][0],
                u,
                2 * group,
                n[pair, 9],
                0.0,
                T[mask],
                p["leaf"][i, mask],
            )
            close(qc, qr)
            equal(hc, hr)
    return count, scenarios, error


def check_inputs(p, z, f, y, banks, res, actions, scores):
    # No late observations, held-out outcomes or future measured references.
    n = np.full_like(z[0], np.nan)
    n[:, :, 1, 0] = z[0, :, :, 1, 0]
    n[:, :, 9] = z[0, :, :, 9]
    visible = np.full(z[1:].shape[:3], np.nan)
    expected = []
    for s in range(3):
        for i, groups in enumerate(p["prefix"]):
            for h in 2 * np.unique(groups):
                visible[s, i, h] = z[s + 1, i, h, 1, 0] + (
                    y[i, 1, 0] - f[s + 1, i, 1, 0]
                )
                expected.append((s, i, h))
    calls = []

    def release(s, i, h):
        calls.append((s, i, h))
        return visible[s, i, h]

    masked = early({k: p[k] for k in ("day", "prefix", "leaf")}, n, banks, release)
    equal(calls, expected)
    for key, v in masked.items():
        equal(v, res[key])
    # Check every actual or alternative middle with the unmodified E30 rule.
    hc, hr = res["hc"][1:], res["hr"][1:]
    hw = np.broadcast_to(res["hr"][0], hc.shape)
    equal(actions % 4, np.stack([hc, hc, hr, hr, hw]))
    equal(hw[0], hw[1])
    equal(hw[0], hw[2])
    for s in range(3):
        for i, d in enumerate(p["day"]):
            u = banks[d][1]
            for h in range(4):
                mask = p["prefix"][i] == h // 2
                if not mask.any():
                    continue
                delta = (
                    z[s + 1, i, h, 4, 0]
                    + (y[i, 4, 0] - f[s + 1, i, 4, 0])
                    - z[0, i, h, 4, 0]
                )
                result = np.full(len(T), -1)
                result[mask] = pick(
                    u,
                    z[0, i],
                    np.array([h, h + 4]),
                    delta + u["mu"][2],
                    T[mask],
                    p["leaf"][i, mask],
                )
                for grid, actual in [
                    (hc, actions[1]),
                    (hr, actions[3]),
                    (hw, actions[4]),
                    (hc ^ 1, scores["alt1"]),
                ]:
                    m = grid[s, i] == h
                    equal(actual[s, i, m], result[m])
                for grid, actual in [
                    (hc, actions[0]),
                    (hr, actions[2]),
                    (hc ^ 1, scores["alt0"]),
                ]:
                    m = grid[s, i] == h
                    equal(actual[s, i, m], res["a"][s + 1, i, m, h % 2])


def audit(p, z, f, y, res, actions, scores):
    days = p["day"]
    old = read(E31 / "choices.npz")
    equal(old["origin"], p["origin"])
    full = np.concatenate([actions, old["actions"]])
    loss = scores["cost"]
    end = z[1:, :, :, 9] - f[1:, :, None, 9] + y[None, :, None, 9]
    close(loss, abs(T - end[..., 0, None]) + 0.25 * abs(end[..., 1, None]))

    def paid(a):
        return loss[
            np.arange(3)[:, None, None],
            np.arange(len(days))[:, None],
            a,
            np.arange(121),
        ]

    cost = paid(full)
    best = np.where(
        p["prefix"] == 0,
        loss[:, :, [0, 1, 4, 5]].min(2),
        loss[:, :, [2, 3, 6, 7]].min(2),
    )
    K = cost - best
    close(K, scores["K"])
    close(cost - loss.min(2), scores["J"])
    weight = np.array([1 / (7 * sum(days == d)) for d in days])

    def avg(v):
        return v.mean(axis=(-1, -3)) @ weight

    k = avg(K)
    close(k, pd.read_csv(OUT / "summary.csv").K)
    close(k[8], 0.9659452017)
    swap = actions[0] % 4 != actions[2] % 4
    g0 = cost[0] - paid(scores["alt0"])
    g1 = cost[1] - paid(scores["alt1"])
    G, G0 = cost[1] - cost[3], cost[0] - cost[2]
    I = (cost[2] - cost[3]) - (cost[0] - cost[1])
    equal(G[~swap], 0.0)
    equal(G0[~swap], 0.0)
    close(G, swap * g1)
    close(G0, swap * g0)
    close(I, G - G0)
    h = cost[1] - np.minimum(cost[1], paid(scores["alt1"]))
    rev = np.where(g0 <= 0, h, 0)
    assert (G <= h + EPS).all() and (rev <= h + EPS).all()
    info = json.loads((OUT / "decision.json").read_text())
    for key, value in dict(
        H=h,
        H_rev=rev,
        captured_rev=swap * rev,
        positive=G.clip(min=0),
        negative=G.clip(max=0),
        switch=swap,
    ).items():
        close(info[key], avg(value))
    qr = res["qr"][1:]
    qgain = np.where(
        actions[0] % 2 == 0, qr[..., 0] - qr[..., 1], qr[..., 1] - qr[..., 0]
    )
    close(info["predicted"], avg(qgain * swap))
    daily = pd.read_csv(OUT / "daily.csv")
    seeds = pd.read_csv(OUT / "seeds.csv")
    support = {}
    refs = {"pi10": 6, "pi01": 7, "early_tail": 9, "D01": 12, "C0": 0, "R0": 2, "W": 4}
    checks = dict(
        G=G,
        G0=G0,
        I=I,
        B_R1=cost[8] - cost[3],
        B_C1=cost[8] - cost[1],
        D11_R1=cost[11] - cost[3],
    )
    checks.update({label + "_R1": cost[row] - cost[3] for label, row in refs.items()})
    for key, v in checks.items():
        ds = np.array([v[:, days == d].mean() for d in DAYS])
        ss = v.mean(-1) @ weight
        close(daily[key], ds)
        close(seeds[key], ss)
        summary = info["comparisons"][key]
        close(summary["mean"], avg(v))
        top = next(j for j, val in enumerate(ds) if abs(val - max(ds)) <= EPS)
        rest = np.delete(ds, top).mean()
        close(summary["without_best"], rest)
        close(summary["without11"], ds[np.array(DAYS) != 11].mean())
        support[key] = bool(sum(ds > EPS) >= 5 and sum(ss > EPS) >= 2 and rest > EPS)
        assert summary["supported"] == support[key]
    S = min(k[list(refs.values())])
    close(S, info["S"])
    close(S - k[3], info["gain_vs_S"])
    strongest = [label for label, index in refs.items() if abs(k[index] - S) <= EPS]
    assert info["strongest"] == strongest
    passed = avg(G) >= 0.05 and support["G"]
    upgrade = (
        passed
        and support["I"]
        and support["B_R1"]
        and support["W_R1"]
        and all(support[label + "_R1"] for label in strongest)
        and S > 0
        and S - k[3] >= 0.1
        and (S - k[3]) / S >= 0.1
    )
    route = (
        "longer_multistage"
        if upgrade
        else ("independent_generator" if avg(rev) >= 0.05 else "midflight_target")
    )
    assert (
        passed == info["main_passed"]
        and upgrade == info["promote"]
        and route == info["route"]
    )
    return dict(G=avg(G), G0=avg(G0), I=avg(I), H=avg(h), H_rev=avg(rev), route=route)


def main():
    t, x, p, _, f, y, idx, z = dataset()
    equal(idx, np.arange(147))
    banks = calibration(t, x)
    res = read(LOCAL / "middle.npz")
    choices = read(LOCAL / "actions.npz")
    equal(choices["origin"], p["origin"])
    equal(res["origin"], p["origin"])
    actions = choices["actions"]
    scores = read(LOCAL / "scores.npz")
    check_inputs(p, z, f, y, banks, res, actions, scores)
    count, scenarios, error = sample_check(t, x, p, z, f, y, banks, res)
    result = audit(p, z, f, y, res, actions, scores)
    result.update(
        scalar_blocks=count,
        scalar_U_calls=scenarios,
        targets=[0, 7.5, 15, 22.5, 30],
        max_Q_error_deg=error,
        actions_checked=actions.size,
        mismatches=0,
        checks=[
            "masked_early",
            "constant_U",
            "original_pick_actual_and_alternate",
            "frozen_E31",
            "shared_prefix",
            "all_costs",
            "bounds",
            "interaction",
            "support",
            "routing",
        ],
    )
    print(result)
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
