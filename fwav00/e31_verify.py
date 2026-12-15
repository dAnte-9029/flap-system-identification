"""Independent leaf expectations, masked replay and matched-loss reconstruction."""
import json
import numpy as np
import pandas as pd
from e31_eval import (
    dataset,
    LOCAL,
    OUT,
    E30,
    CAL,
    SEEDS,
    DAYS,
    EPS,
    T,
    read,
    equal,
    close,
    choose,
    policy,
    decision,
)


def reconstruct(t, x, d):
    r = x[x.day != d]
    ref = read(CAL / f"cal{d}.npz")
    saved = read(LOCAL / f"bank{d}.npz")
    equal(saved["idx"], r.idx)
    equal(saved["origin"], r.index)
    equal(saved["days"], r.day)
    equal(ref["origin"], r.index)
    p = np.array([1 / (6 * sum(r.day == day)) for day in r.day])
    equal(p, saved["p"])
    err = np.rad2deg(t[r.idx, 6:, :5] - ref["paths"]) * r.sign.values[:, None, None]
    features = err[:, 4][:, [4, 0]]
    errors = np.c_[err[:, 9, 4] - err[:, 4, 4], err[:, 9, 0]]
    close(features, saved["x"])
    close(errors, saved["rq"])
    sd = np.sqrt(
        np.average(
            (features - np.average(features, axis=0, weights=p)) ** 2, axis=0, weights=p
        )
    )
    close(sd, saved["sd"])
    return features, errors, p, sd


def local(ref, x):
    features, errors, p, sd = ref
    dist = np.zeros(len(p))
    for col in range(2):
        if sd[col] >= 1e-9:
            dist += ((features[:, col] - x[col]) / sd[col]) ** 2
    mass = 0.0
    for j in np.argsort(dist):
        mass += p[j]
        if mass >= 0.25:
            break
    w = p * np.exp(-dist / (2 * max(dist[j], 1e-12)))
    w /= w.sum()
    moved = (
        errors
        + np.average(errors, weights=w, axis=0)
        - np.average(errors, weights=p, axis=0)
    )
    close(w @ errors, p @ moved)
    return w, moved


def expectations(end, correction, rq, prob, targets, default, h):
    costs = []
    for yaw, roll in end:
        yaw_loss = abs(targets[:, None] - (yaw + rq[:, 0] + correction))
        roll_loss = abs(roll + rq[:, 1]) * 0.25
        costs.append(np.sum((yaw_loss + roll_loss) * prob, axis=1))
    gap = costs[1] - costs[0]
    best = np.minimum(*costs)
    left, right = [v <= best + EPS for v in costs]
    chosen = np.where(~left | (right & (default == h + 4)), h + 4, h)
    return gap, chosen


def verify():
    t, x, p, _, f, y, ids, z = dataset()
    equal(ids, np.arange(147))
    frozen = read(E30 / "actions.npz")["actions"]
    c = read(LOCAL / "choices.npz")
    a = c["actions"]
    equal(a[:5], frozen)
    equal(a[5:] % 4, frozen[[1, 1, 0]] % 4)
    days = p["day"]
    models = {d: read(LOCAL / f"bank{d}.npz") for d in DAYS}
    us = {d: read(E30 / f"u{d}.npz") for d in DAYS}
    refs = {d: reconstruct(t, x, d) for d in DAYS}
    weights = {}
    for d in DAYS:
        rec = read(LOCAL / f"weights{d}.npz")
        for key, w in zip(zip(rec["seed"], rec["origin"], rec["h"]), rec["w"]):
            assert key not in weights
            weights[key] = w
    # Keep only executed 1.0 s observations. No outcome, future state or command.
    allowed = np.full_like(z[1:], np.nan)
    for i in range(len(days)):
        for s in range(3):
            for h in np.unique(frozen[:2, s, i] % 4):
                allowed[s, i, h, 4] = z[s + 1, i, h, 4] + (y[i, 4] - f[s + 1, i, 4])

    def release(s, i, h):
        obs = allowed[s, i, h, 4]
        assert np.isfinite(obs).all()
        return obs

    masked_n = np.full_like(z[0], np.nan)
    masked_n[:, :, [4, 9]] = z[0][:, :, [4, 9]]
    masked, masked_g, _, _ = choose(
        models, us, {"day": days, "leaf": p["leaf"]}, frozen, masked_n, release
    )
    equal(masked, a[[3, 5, 6, 7]])
    equal(masked_g, c["gaps"])
    # Degenerate kernel, E0 reachable/unreachable and tolerance boundary checks.
    m = models[DAYS[0]]
    constant = dict(m, x=np.zeros_like(m["x"]), sd=np.zeros(2))
    w, ad, gd, am, gm = policy(
        constant, np.zeros(2), np.zeros(2), z[0, 0, [0, 4], 9], T, p["leaf"][0], 0, True
    )
    equal(w, m["p"])
    equal(ad, am)
    equal(gd, gm)
    equal(
        decision(np.array([EPS, -EPS, 0, -2 * EPS]), np.array([0, 0, 1, 0]), 1),
        [1, 1, 1, 5],
    )
    maxgap = maxw = 0.0
    checked = 0
    for i, d in enumerate(days):
        u = us[d]
        features, rq, prob, sd = refs[d]
        for s, seed in enumerate(SEEDS):
            mid = a[[1, 0], s, i] % 4
            for h in np.unique(mid):
                obs = z[s + 1, i, h, 4] - f[s + 1, i, 4] + y[i, 4]
                delta = obs - z[0, i, h, 4]
                w, moved = local(refs[d], delta)
                stored = weights.pop((seed, p["origin"][i], h))
                close(w, stored)
                maxw = max(maxw, float(abs(w - stored).max()))
                old_err = np.c_[u["xi"] + u["mu"][2], u["roll"]]
                for j, (sample, mass) in enumerate(
                    [(old_err, prob), (moved, prob), (rq, w), (rq, w)]
                ):
                    group = int(j == 3)
                    mask = mid[group] == h
                    if not mask.any():
                        continue
                    gap, leaf = expectations(
                        z[0, i, [h, h + 4], 9],
                        delta[0],
                        sample,
                        mass,
                        T[mask],
                        p["leaf"][i, mask],
                        h,
                    )
                    expected = c["gaps"][j, s, i, mask]
                    close(gap, expected)
                    maxgap = max(maxgap, float(abs(gap - expected).max()))
                    equal(leaf, a[[3, 5, 6, 7][j], s, i, mask])
                    checked += len(leaf)
                    if j >= 2:
                        diag = [
                            1 / (w @ w),
                            max(w[models[d]["days"] == g].sum() for g in DAYS),
                        ]
                        close(
                            c["stats"][group, :, s, i][:, mask],
                            np.tile(diag, (len(leaf), 1)).T,
                        )
    assert not weights and checked == 4 * 53361
    score = read(LOCAL / "scores.npz")
    actual = z[1:, :, :, 9] - f[1:, :, None, 9] + y[None, :, None, 9]
    loss = abs(actual[..., 0, None] - T) + abs(actual[..., 1, None]) / 4

    def paid(leaf):
        return loss[
            np.arange(3)[:, None, None],
            np.arange(len(days))[:, None],
            leaf,
            np.arange(121),
        ]

    first = np.where(
        p["prefix"] == 0,
        loss[:, :, [0, 1, 4, 5]].min(2),
        loss[:, :, [2, 3, 6, 7]].min(2),
    )
    cost = paid(a)
    other = paid((a + 4) % 8)
    tail = (cost - other).clip(min=0)
    middle = np.minimum(cost, other) - first
    k = cost - first
    close(k, score["K"])
    close(cost - loss.min(2), score["J"])
    close(tail, score["tail"])
    close(middle, score["middle"])
    for j, row in enumerate([3, 5, 6]):
        same = a[row] == a[1]
        close(np.where(same, tail[row], 0), score["missed"][j])
        close(np.where(same, 0, tail[row]), score["wrong"][j])
        close(middle[1] + score["missed"][j] + score["wrong"][j], k[row])
    base = a[1] % 4
    close((c["gaps"][:3] - (paid(base + 4) - paid(base))) ** 2, score["mse"])
    same = a[6] % 4 == a[7] % 4
    equal(a[6][same], a[7][same])
    equal(c["gaps"][2][same], c["gaps"][3][same])
    equal(k[6][same], k[7][same])
    wt = np.array([1 / (7 * sum(days == d)) for d in days])

    def avg(v):
        return v.mean(axis=(-1, -3)) @ wt

    summary = pd.read_csv(OUT / "summary.csv")
    close(avg(k), summary.K)
    close(avg(k)[[3, 1, 2]], [0.9659452017, 1.0452171268, 1.0243485896])
    close(avg(tail), summary["tail"])
    close(avg(middle), summary.middle)
    result = json.loads((OUT / "decision.json").read_text())
    daily = pd.read_csv(OUT / "daily.csv")
    seeds = pd.read_csv(OUT / "seeds.csv")
    for key, l, r in [
        ("G", 3, 6),
        ("G_shape", 5, 6),
        ("B_M11", 3, 5),
        ("E_D11", 1, 6),
        ("L_D11", 2, 6),
        ("D01_D11", 7, 6),
    ]:
        gain = k[l] - k[r]
        ds = np.array([gain[:, days == d].mean() for d in DAYS])
        ss = gain.mean(-1) @ wt
        close(daily[key], ds)
        close(seeds[key], ss)
        info = result["comparisons"][key]
        close(info["mean"], avg(gain))
        rest = np.delete(ds, np.argmax(ds)).mean()
        close(info["without_best"], rest)
        close(info["without11"], ds[np.array(DAYS) != 11].mean())
        assert info["support"] == bool(
            sum(ds > EPS) >= 5 and sum(ss > EPS) >= 2 and rest > EPS
        )
    for key, v in dict(
        missed_saved=score["missed"][0] - score["missed"][2],
        wrong_saved=score["wrong"][0] - score["wrong"][2],
        middle_gain=middle[7] - middle[6],
        tail_gain=tail[7] - tail[6],
        middle_disagree=~same,
        shape_disagree=a[5] != a[6],
    ).items():
        close(result[key], avg(v))
    close(result["delta_same"], min(avg(k[1]), avg(k[7])) - avg(k[6]))
    close(avg(k[3] - k[6]), result["missed_saved"] + result["wrong_saved"])
    assert (
        avg(k[3] - k[6]) < 0.05
        and not result["main_passed"]
        and result["retain"] == "pi11"
    )
    assert (
        result["shape_supported"]
        and result["comparisons"]["G_shape"]["support"]
        and avg(k[5] - k[6]) > EPS
    )
    assert not result["promote"] and result["route"] == "middle_with_late_choice"
    audit = dict(
        gap_checks_including_B=checked,
        new_choices=3 * 53361,
        mismatches=0,
        max_gap_error_deg=maxgap,
        max_weight_error=maxw,
        G=avg(k[3] - k[6]),
        checks=[
            "E30_actions_and_scores",
            "fold_identity",
            "masked_observations",
            "shared_middle",
            "equal_means",
            "constant_kernel",
            "tie_break",
            "leaf_expectations",
            "K_J_tail",
            "missed_wrong",
            "same_rule_decomposition",
            "support_and_route",
        ],
    )
    print(audit)
    (OUT / "verification.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    verify()
