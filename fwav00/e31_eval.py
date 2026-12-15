"""Late decisions on E30's locked middle segments. No additional rollout."""
import numpy as np
from e30_eval import (
    dataset,
    select,
    settle,
    NAMES as BASE,
    OLD as CAL,
    LOCAL as E30,
    OUT as REF,
    T,
    EPS,
    DAYS,
    directed,
    read,
    equal,
    weights,
)
from e27_evaluate import SEEDS

LOCAL = E30.with_name("fwav00-e31")
OUT = REF.with_name("diagnostics_e31")
NAMES = BASE + ["M11", "D11", "D01"]
PAIR = [3, 5, 6]


def close(a, b):
    np.testing.assert_allclose(a, b, atol=EPS, rtol=0, equal_nan=False)


def lock(name, **values):
    path = LOCAL / (name + ".npz")
    if path.exists():
        saved = read(path)
        assert saved.keys() == values.keys()
        for key, value in values.items():
            equal(saved[key], value)
    else:
        with path.open("xb") as stream:
            np.savez(stream, **values)


def banks(t, x):
    models = {}
    for d, count in zip(DAYS, [221, 242, 177, 217, 194, 209, 222]):
        rows = x[x.day != d]
        assert len(rows) == count and set(rows.day) == set(DAYS) - {d}
        assert (rows["mode"] == 3).all() and 26 not in set(rows.fid)
        u = read(E30 / f"u{d}.npz")
        cal = read(CAL / f"cal{d}.npz")
        equal(rows.index, u["origin"])
        equal(rows.index, cal["origin"])
        equal(rows.idx, cal["idx"])
        p = u["p"]
        equal(p, weights(rows.day.values))
        sign = rows.sign.values[:, None, None]
        e = directed(t[rows.idx, 6:, :5], sign) - directed(cal["paths"], sign)
        a = e[:, 4]
        rq = np.column_stack([e[:, 9, 0] - a[:, 0], e[:, 9, 1]])
        close(p @ rq[:, 0], u["mu"][2])
        equal(rq[:, 1], u["roll"])
        sd = np.sqrt(p @ ((a - p @ a) ** 2))
        model = dict(p=p, x=a, rq=rq, sd=sd, days=rows.day.values)
        lock(f"bank{d}", origin=rows.index, idx=rows.idx, **model)
        models[d] = model
    return models


def kernel(model, x):
    p, sd = model["p"], model["sd"]
    active = sd >= EPS
    if not active.any():
        return p.copy()
    distance = np.linalg.norm((model["x"][:, active] - x[active]) / sd[active], axis=1)
    order = np.argsort(distance, kind="stable")
    index = np.searchsorted(np.cumsum(p[order]), 0.25)
    bandwidth = max(distance[order[index]], 1e-6)
    logw = np.log(p) - 0.5 * (distance / bandwidth) ** 2
    w = np.exp(logw - logw.max())
    return w / w.sum()


def diff(end, delta, targets, rq, prob):
    def cost(k):
        yaw = end[k, 0] + delta + rq[:, 0]
        return abs(yaw[:, None] - targets) + 0.25 * abs(end[k, 1] + rq[:, 1, None])

    return prob @ (cost(1) - cost(0))


def decision(g, default, h):
    tie = np.where(default == h + 4, h + 4, h)
    return np.where(abs(g) <= EPS, tie, np.where(g < 0, h + 4, h))


def policy(model, visible, ref, end, targets, default, h, with_mean):
    x = visible - ref
    w = kernel(model, x)
    p, rq = model["p"], model["rq"]
    gd = diff(end, x[0], targets, rq, w)
    ad = decision(gd, default, h)
    if not with_mean:
        return w, ad, gd, None, None
    moved = rq + (w @ rq - p @ rq)
    close(p @ moved, w @ rq)
    gm = diff(end, x[0], targets, moved, p)
    return w, ad, gd, decision(gm, default, h), gm


def choose(models, us, p, old, n, release):
    # Rows correspond to B, M11, D11 and D01. Only B uses the E30 scenarios.
    actions = np.full((4, *old.shape[1:]), -1, int)
    gaps = np.full_like(actions, np.nan, dtype=float)
    stats = np.full((2, 2, *old.shape[1:]), np.nan)
    blocks = []
    for i, day in enumerate(p["day"]):
        m, u = models[day], us[day]
        for s in range(3):
            e, o = old[[1, 0], s, i] % 4
            for h in np.union1d(e, o):
                em, om = e == h, o == h
                mask = em | om
                obs = release(s, i, h)
                ref = n[i, h, 4]
                end = n[i, [h, h + 4], 9]
                default = p["leaf"][i, mask]
                w, ad, gd, am, gm = policy(
                    m, obs, ref, end, T[mask], default, h, em.any()
                )
                blocks.append((s, i, h, w))
                diag = np.array([1 / (w @ w), np.bincount(m["days"], weights=w).max()])
                for group, (row, used) in enumerate([(2, em), (3, om)]):
                    stats[group, :, s, i][:, used] = diag[:, None]
                    actions[row, s, i, used] = ad[used[mask]]
                    gaps[row, s, i, used] = gd[used[mask]]
                if em.any():
                    actions[1, s, i, em] = am[em[mask]]
                    gaps[1, s, i, em] = gm[em[mask]]
                    samples = np.column_stack([u["mu"][2] + u["xi"], u["roll"]])
                    gb = diff(end, obs[0] - ref[0], T[em], samples, u["p"])
                    gaps[0, s, i, em] = gb
                    actions[0, s, i, em] = decision(gb, p["leaf"][i, em], h)
    assert np.isfinite(gaps).all() and np.isfinite(stats).all()
    equal(actions[0], old[3])
    equal(actions % 4, old[[1, 1, 1, 0]] % 4)
    same = old[0] % 4 == old[1] % 4
    equal(actions[2][same], actions[3][same])
    equal(gaps[2][same], gaps[3][same])
    return actions, gaps, stats, blocks


def main():
    LOCAL.mkdir(exist_ok=True, mode=0o700)
    OUT.mkdir(exist_ok=True)
    t, x, p, _, f, y, idx, z = dataset()
    equal(idx, np.arange(147))
    equal(np.unique(p["day"], return_counts=True)[1], [11, 1, 44, 24, 34, 25, 8])
    assert len(set(p["fid"])) == 30 and SEEDS == [17, 29, 43]
    models = banks(t, x)
    us = {d: read(E30 / f"u{d}.npz") for d in DAYS}
    old = select(us, p, z, f, y, idx)
    frozen = read(E30 / "actions.npz")
    equal(frozen["origin"], p["origin"])
    equal(old, frozen["actions"])

    def release(s, i, h):
        return z[s + 1, i, h, 4] + (y[i, 4] - f[s + 1, i, 4])

    a, gaps, stats, blocks = choose(models, us, p, old, z[0], release)
    for d in DAYS:
        rows = [r for r in blocks if p["day"][r[1]] == d]
        s, i, h, w = zip(*rows)
        lock(
            f"weights{d}",
            seed=np.array(SEEDS)[list(s)],
            origin=p["origin"][list(i)],
            h=h,
            w=w,
        )
    actions = np.concatenate([old, a[1:]])
    lock("choices", origin=p["origin"], actions=actions, gaps=gaps, stats=stats)
    # Settlement and comparison to E30's paid losses only after the lock.
    _, cost, paid, K, J = settle(z, f, y, actions)
    prev = read(E30 / "scores.npz")
    for v, key in [(K, "K"), (J, "J"), (paid, "paid")]:
        close(v[:5], prev[key][:5])
    s = np.arange(3)[:, None, None]
    i = np.arange(len(idx))[:, None]

    def take(leaf):
        return cost[s, i, leaf, np.arange(len(T))]

    h = actions % 4
    tail = paid - np.minimum(take(h), take(h + 4))
    middle = K - tail
    close(middle[1], prev["middle"])
    close(tail[1], prev["V"])
    v = paid[1] - take((old[1] + 4) % 8)
    changed = actions[PAIR] != old[1]
    missed = (~changed) * v.clip(min=0)
    wrong = changed * (-v).clip(min=0)
    close(missed + wrong, tail[PAIR])
    close(K[PAIR], middle[1][None] + missed + wrong)
    close(K[3] - K[6], tail[3] - tail[6])
    same = h[6] == h[7]
    equal(K[6][same], K[7][same])
    truth = take(h[1] + 4) - take(h[1])
    lock(
        "scores",
        K=K,
        J=J,
        middle=middle,
        tail=tail,
        changed=changed,
        missed=missed,
        wrong=wrong,
        mse=(gaps[:3] - truth) ** 2,
    )
    print(len(blocks), actions.shape)


if __name__ == "__main__":
    main()
