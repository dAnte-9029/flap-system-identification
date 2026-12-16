"""Settle locked policies separately under each scoring stream."""
import json
import numpy as np
import pandas as pd
from e38_replay import cohort, get, save, DAYS, directed, read, same, OUT
from e38_plan import TARGET, CUT, EPS, execute


def inputs():
    common = get("common")
    days = common["day"]
    policies = [get(f"policy{d}") for d in np.unique(days)]
    policy = {
        k: np.concatenate([f[k] for f in policies])
        for k in ["origin", "b", "kind", "theta", "pi", "A", "B"]
    }
    same(common["origin"], policy["origin"])
    assert json.loads(str(get("settings")["config"])) == json.loads(
        (OUT / "policy.json").read_text()
    )
    a, rows = cohort()
    keep = np.isin(a["origin"][rows], common["origin"])
    same(a["origin"][rows][keep], common["origin"])
    old, new, delta = [], [], []
    for d in DAYS:
        prev = read(f"paths{d}")
        fresh = get(f"paths{d}")
        fact = read(f"facts{d}")
        idx = prev["rows"]
        same(idx, fresh["rows"])
        mask = np.isin(fact["rows"], idx)
        same(idx, fact["rows"][mask])
        assert fact["valid"][mask].all()
        sign = a["sign"][idx, None, None]
        for dest, f in ((old, prev), (new, fresh)):
            dest.extend(directed(f["paths"][:, 1:], sign[:, None, None]))
        delta.extend(
            directed(a["t"][idx, 6:, :5], sign)[:, None]
            - directed(fact["paths"][mask, 1:], sign[:, None])
        )
    pair = read("choices")["pair"][:, 1].reshape(-1, 42)
    return (
        common,
        policy,
        keep,
        pair,
        np.array(old),
        np.array(new),
        np.array(delta)[:, :, None],
    )


def settle(path):
    # origin, seed, target, [exit], time, coordinate
    goals = TARGET.ravel().reshape(1, 1, 42, *([1] * (path.ndim - 4)))
    ok = (abs(path[..., 0] - goals) <= 2) & (abs(path[..., 1]) <= 10)
    y = ok[..., -3:].all(-1)
    w = (ok[..., 3:-2] & ok[..., 4:-1] & ok[..., 5:]).any(-1)
    assert (y <= w).all()
    return y, w


def metrics(label, y, w):
    return {
        label + "_" + k: v.mean(tuple(range(1, v.ndim)))
        for k, v in dict(
            S=y,
            shallow=y[..., ::2],
            deep=y[..., 1::2],
            W=w,
            transient=w & ~y,
            dualY=y[..., ::2] & y[..., 1::2],
            dualW=w[..., ::2] & w[..., 1::2],
        ).items()
    }


def avg(day, values):
    return {
        k: np.mean([v[day == d].mean() for d in np.unique(day)])
        for k, v in values.items()
    }


def score(mode, common, policy, keep, pair, old, new, delta):
    day = common["day"]
    if mode == "offset":
        old = old + delta
        new = new + delta
    oldpaths = old[
        np.arange(len(old))[:, None, None], np.arange(3)[:, None], pair[:, None]
    ]
    ly, lw = settle(oldpaths)
    full = avg(read("choices")["day"], metrics("L", ly, lw))
    ref = pd.read_csv(OUT.parent / "diagnostics_e37/summary.csv").set_index("scoring")
    np.testing.assert_allclose(full["L_dualW"], ref.at[mode, "L3"], rtol=0, atol=EPS)
    result = metrics("L", ly[keep], lw[keep])
    i, s, t = np.indices((len(day), 3, 42))
    base = policy["b"][i, t]
    leaf = base[..., None] // 6 * 6 + np.arange(6)
    block = new[keep][i[..., None], s[..., None], leaf]
    y, w = settle(block)
    n = common["n"][i[..., None], leaf].reshape(-1, 6, 15, 2)
    active = block[..., 5, :, 0].reshape(-1, 15)
    target = TARGET.ravel()[t].ravel()
    kind = policy["kind"][i, t].reshape(-1, 5)
    theta = policy["theta"][i, t].reshape(-1, 5)
    exits = {"B": base % 6}
    for label, k, h in [
        ("Z", np.full_like(kind, CUT), np.zeros_like(theta)),
        ("A", kind, theta),
    ]:
        exits[label] = execute(
            lambda rows, j: active[rows, j], n, target, k, h
        ).reshape(i.shape)
    record = dict(y=y, w=w)
    for label, r in exits.items():
        hit, window = y[i, s, t, r], w[i, s, t, r]
        result.update(metrics(label, hit, window))
        record.update({label: r + 5, label + "Y": hit, label + "W": window})
    a, b = record["AY"], record["BY"]
    ra, rb = exits["A"], exits["B"]
    oracle = y.any(-1)
    mixed = oracle & ~y.all(-1)
    mixture = (policy["pi"][:, None] * y).sum(-1)
    record.update(M=mixture, O=oracle)
    save(mode, **record)
    for k, v in dict(
        O=oracle,
        M=mixture,
        fail_all=~oracle,
        pass_all=y.all(-1),
        mixed=mixed,
        earlier=ra < rb,
        later=ra > rb,
        unchanged=ra == rb,
        recovered=a & ~b,
        lost=b & ~a,
        cal_A=policy["A"],
        cal_B=policy["B"],
    ).items():
        result[k] = v.mean(tuple(range(1, v.ndim)))
    for k, l, r in [
        ("G", "A_S", "B_S"),
        ("A_Z", "A_S", "Z_S"),
        ("A_M", "A_S", "M"),
        ("Z_B", "Z_S", "B_S"),
        ("room", "O", "B_S"),
        ("cal_G", "cal_A", "cal_B"),
    ]:
        result[k] = result[l] - result[r]
    np.testing.assert_allclose(
        result["G"], result["recovered"] - result["lost"], rtol=0, atol=EPS
    )

    def group(mask):
        return dict(
            scoring=mode,
            n=int(mask.sum()),
            **avg(day[mask], {k: v[mask] for k, v in result.items()}),
        )

    return (
        dict(scoring=mode, **full),
        group(day > 0),
        [dict(day=d, **group(day == d)) for d in np.unique(day)],
        [dict(removed=d, **group(day != d)) for d in np.unique(day)],
    )


def decision(covered, main, raw, daily, leave):
    positive = sum(r["G"] > EPS for r in daily)
    minimum = min(r["G"] for r in leave)
    passed = (
        covered
        and main["G"] >= 0.01
        and positive >= 5
        and minimum > EPS
        and raw["G"] > EPS
    )
    z = main["Z_B"] > EPS and raw["Z_B"] > EPS and main["Z_dualW"] >= main["B_dualW"]
    if not covered:
        route = "support"
    elif main["room"] < 0.01:
        route = "correction"
    elif passed:
        if (
            main["A_M"] > EPS
            and main["A_Z"] > EPS
            and main["A_dualW"] >= main["B_dualW"]
        ):
            route = "hierarchical"
        elif z and main["A_Z"] <= EPS:
            route = "simple_Z"
        else:
            route = "retain_B"
    elif z:
        route = "candidate_Z"
    else:
        route = "B_exit_bias" if main["cal_G"] >= 0.01 else "B_roll_trend"
    return dict(
        coverage=bool(covered),
        positive_days=int(positive),
        min_deleted=minimum,
        passed=bool(passed),
        route=route,
    )


def main():
    args = inputs()
    rows = [score(mode, *args) for mode in ("offset", "raw")]
    for name, items in zip(("L_full", "summary", "daily", "deletions"), zip(*rows)):
        if isinstance(items[0], list):
            items = sum(items, [])
        pd.DataFrame(items).to_csv(OUT / (name + ".csv"), index=False)
    result = decision(args[0]["passed"], rows[0][1], rows[1][1], *rows[0][2:])
    (OUT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
