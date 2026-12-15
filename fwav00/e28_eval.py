"""Select within the fixed prefix using only the released observation and N."""
import json
import numpy as np
import pandas as pd
from e28_fit import LOCAL, OLD, OUT, PREV, T, EPS, DAYS, predict, lock
from e27_evaluate import inputs, act, SEEDS
from e25_design import close

METHODS = ["E0", "E1", "U0", "U", "S", "C"]


def choose(cost, default):
    gap = cost[..., 1] - cost[..., 0]
    return np.where(abs(gap) <= EPS, default % 2, gap < 0).astype(int)


def policy(model, n, obs, targets, default):
    # n has just two precomputed candidates, obs is a single two-angle record.
    x = obs - n[0, 1]
    g, miss = predict(model, x)
    remaining = n[:, 9, 0] - n[:, 1, 0] + g[:, None]
    end = obs[0] + remaining
    close(end, n[:, 9, 0] + x[0] + g[:, None])
    u0 = n[:, 9, 0] + model["ubar"] + model["U"]
    centers = np.vstack([u0, end])
    roll = 0.25 * (abs(n[:, 9, 1, None] + model["roll"]) @ model["p"])
    expected = (
        abs(centers[:, None, :, None] + model["xi"] - targets[None, :, None, None])
        @ model["p"]
        + roll
    )
    assert np.isfinite(expected).all()
    return choose(expected, default), remaining, roll, miss


def select(prefix, e0, n, visible, models, days):
    actions = np.empty((4, 3, len(days), len(T)), int)
    predicted = np.empty((3, 3, len(days), len(T), 2))
    penalties = np.empty((3, len(days), len(T), 2))
    fallback = np.zeros((3, len(days), len(T)), bool)
    for i, d in enumerate(days):
        for k in (0, 1):
            mask = prefix[i] == k
            if not mask.any():
                continue
            for s in range(3):
                choices, b, r, miss = policy(
                    models[d],
                    n[i, 2 * k : 2 * k + 2],
                    visible[s, i, k],
                    T[mask],
                    e0[i, mask],
                )
                actions[:, s, i][:, mask] = choices + 2 * k
                predicted[:, s, i][:, mask] = b[:, None, :]
                penalties[s, i, mask] = r
                fallback[s, i, mask] = miss
    return actions, predicted, penalties, fallback


def evaluate():
    with np.load(LOCAL / "prefix.npz") as data:
        prefix, e0, n, days = [data[k] for k in ["prefix", "leaf", "n", "day"]]
    models = {}
    for d in DAYS:
        with np.load(LOCAL / f"fit{d}.npz") as m:
            models[d] = dict(m)
    sub, trees, _, z, f, y = inputs()
    close(n, z[0])
    np.testing.assert_array_equal(days, sub.day)
    visible = z[1:, :, ::2, 1] + (y[:, 1] - f[1:, :, 1])[:, :, None]
    choices, b, penalty, miss = select(prefix, e0, n, visible, models, days)
    baseline = np.stack(
        [act(trees, v, n[:, ::2, 1])[1][:, :2] for v in visible], axis=1
    )
    baseline = baseline.transpose(2, 1, 0, 3)
    np.testing.assert_array_equal(baseline[0], np.broadcast_to(e0, baseline[0].shape))
    actions = np.concatenate([baseline, choices])
    lock("choices", actions=actions, b=b, penalty=penalty, fallback=miss)
    # Settlement and oracle diagnostics start only after choices are fixed.
    end = z[1:, :, :, 9] + (y[:, 9] - f[1:, :, 9])[:, :, None]
    costs = abs(end[..., 0, None] - T) + 0.25 * abs(end[..., 1, None])
    with np.load(OLD / "evaluation.npz") as prev:
        np.testing.assert_array_equal(
            actions[:2], prev["actions"][1:, :, :2].transpose(2, 0, 1, 3)
        )
        close(costs, prev["losses"][1:])
    i = np.arange(len(sub))[:, None]
    j = np.arange(3)[:, None, None]
    leaf = prefix[..., None] * 2 + np.arange(2)
    yaw = end[j[..., None], i[..., None], leaf, 0]
    pair = costs[j[..., None], i[..., None], leaf, np.arange(len(T))[:, None]]
    paid = costs[j, i, actions, np.arange(len(T))]
    J = paid - costs.min(2)
    K = paid - pair.min(-1)
    common = pair.min(-1) - costs.min(2)
    for k in [0, 2, 3, 4, 5]:
        close(J[k] - K[k], common)
    original = pd.read_csv(PREV / "policies.csv")
    for k in range(2):
        close(
            mean(J[k], days),
            original[(original.model == "P") & (original.policy == METHODS[k])].J.iloc[
                0
            ],
        )
    oracle = choose(abs(yaw - T[:, None]) + penalty, e0)
    kpsi = np.take_along_axis(pair, oracle[..., None], -1)[..., 0] - pair.min(-1)
    actual = yaw - visible[j, i, prefix, 0][..., None]
    mse = ((b - actual) ** 2).mean(-1)
    err = y - f[0]
    facts = []
    fact_miss = []
    for d, e in zip(days, err):
        g, missing = predict(models[d], e[1])
        facts.append((e[9, 0] - e[1, 0] - g) ** 2)
        fact_miss.append(missing)
    facts = np.array(facts).T
    np.savez(
        LOCAL / "scores.npz",
        K=K[[0, 2, 3, 4, 5]],
        J=J,
        kpsi=kpsi,
        mse=mse,
        facts=facts,
        oracle=oracle,
        common=common,
    )
    summarize(days, K, J, kpsi, mse, facts, common, actions, miss, fact_miss, prefix)


def daily(v, days):
    return np.stack([v[..., days == d, :].mean((-2, -1)) for d in DAYS], axis=-1)


def mean(v, days):
    return daily(v, days).mean()


def summarize(days, K, J, kpsi, mse, facts, common, actions, miss, fact_miss, prefix):
    kd = daily(K, days).mean(1)
    jd = daily(J, days).mean(1)
    above = daily(J > 1, days).mean(1)
    md = daily(mse, days).mean(1)
    fd = np.stack([facts[:, days == d].mean(1) for d in DAYS], 1)
    rows = []
    for k, key in enumerate(METHODS):
        rows.append(
            dict(
                method=key,
                K=kd[k].mean() if k != 1 else None,
                J=jd[k].mean(),
                above=above[k].mean(),
                worst=jd[k].max(),
                worst_day=DAYS[jd[k].argmax()],
                pair_rmse=np.sqrt(md[k - 3].mean()) if k >= 3 else None,
                fact_rmse=np.sqrt(fd[k - 3].mean()) if k >= 3 else None,
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False, na_rep="NA")
    byday = pd.DataFrame(
        dict(
            day=DAYS,
            starts=[sum(days == d) for d in DAYS],
            prefix=daily(common, days).mean(0),
            Kpsi=daily(kpsi, days).mean(0),
        )
    )
    for k, key in enumerate(METHODS):
        if k != 1:
            byday["K_" + key] = kd[k]
        byday["J_" + key] = jd[k]
        if k >= 3:
            byday["pair_mse_" + key] = md[k - 3]
            byday["fact_mse_" + key] = fd[k - 3]
    delta = K[3] - K[5]
    ds = daily(delta, days)
    day = ds.mean(0)
    seed = ds.mean(1)
    byday["update"] = kd[2] - kd[3]
    byday["sign_gain"] = kd[3] - kd[4]
    byday["magnitude_gain"] = kd[4] - kd[5]
    byday["delta"] = day
    changed = actions[3] != actions[5]
    masks = {
        "correct": changed & (delta > EPS),
        "wrong": changed & (delta < -EPS),
        "tie": changed & (abs(delta) <= EPS),
    }
    parts = []
    for k, group in [
        ("all", np.ones_like(prefix, bool)),
        ("AL", prefix == 0),
        ("BH", prefix == 1),
    ]:
        stats = dict(
            group=k, weight=mean(group[None], days), delta=mean(delta * group, days)
        )
        for label, mask in masks.items():
            stats[label + "_weight"] = mean(mask & group, days)
            contrib = daily(delta * mask * group, days).mean(0)
            stats[label + "_gain"] = contrib.mean()
            if k == "all":
                byday[label + "_gain"] = contrib
        parts.append(stats)
    pd.DataFrame(parts).to_csv(OUT / "switches.csv", index=False)
    byday.to_csv(OUT / "daily.csv", index=False)
    pd.DataFrame(
        dict(
            seed=SEEDS,
            delta=seed,
            K_U=daily(K[3], days).mean(1),
            K_C=daily(K[5], days).mean(1),
        )
    ).to_csv(OUT / "seeds.csv", index=False)
    best = np.flatnonzero(day >= day.max() - EPS)[0]
    rest = np.delete(day, best).mean()
    gain = day.mean()
    ku = kd[3].mean()
    ref = min(jd[:2].mean(1))
    magnitude = kd[4] - kd[5]
    stable = bool(
        np.sqrt(md[0].mean()) - np.sqrt(md[2].mean()) > EPS
        and sum(md[0] - md[2] > EPS) >= 5
    )
    passed = bool(
        ku > 0
        and gain >= 0.10
        and gain >= 0.10 * ku
        and sum(day > EPS) >= 5
        and sum(seed > EPS) >= 2
        and rest > EPS
        and jd[5].mean() <= ref + EPS
    )
    oracle = mean(kpsi, days)
    if passed:
        route = "multistage_C"
    elif ku < 0.10 or (ref - jd[3].mean() >= 0.10 and gain <= EPS):
        route = "multistage_U"
    elif oracle >= ku / 2:
        route = "roll_penalty"
    elif stable:
        route = "cost_difference"
    else:
        route = "turn_history"
    result = dict(
        delta=gain,
        relative=gain / ku if ku else None,
        positive_days=int(sum(day > EPS)),
        positive_seeds=int(sum(seed > EPS)),
        best_day=DAYS[best],
        without_best=rest,
        without11=np.delete(day, DAYS.index(11)).mean(),
        update=byday["update"].mean(),
        sign_gain=byday.sign_gain.mean(),
        magnitude_gain=magnitude.mean(),
        magnitude_days=int(sum(magnitude > EPS)),
        magnitude_supported=bool(
            magnitude.mean() >= 0.05 and sum(magnitude > EPS) >= 5
        ),
        prediction_days=int(sum(md[0] - md[2] > EPS)),
        prediction_stable=stable,
        prefix_loss=mean(common, days),
        Kpsi=oracle,
        passed=passed,
        route=route,
        fallback_cells=int(miss.sum()),
        fallback_facts=int(sum(fact_miss)),
    )
    print(result)
    (OUT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    evaluate()
    cfg = dict(
        plan="36705e0",
        baseline="740ccdd",
        days=DAYS,
        seeds=SEEDS,
        targets=[0, 30, 0.25],
        prefix="E0",
        leaves="ALBH",
        observation=0.4,
        commit=0.6,
        horizon=2.0,
        roll=0.25,
        EPS=EPS,
        rcond=1e-12,
        main_min=0.10,
        relative_min=0.1,
        magnitude_min=0.05,
        min_days=5,
        min_seeds=2,
    )
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
