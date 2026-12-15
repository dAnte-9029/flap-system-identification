"""Frozen U and prefix-limited observation release. Settle only after action lock."""
import numpy as np
from e28_fit import weights, OLD
from e27_solve import directed, T, EPS, DAYS
from e30_support import LOCAL, OUT, OLD as E28, source, lock, read, equal

NAMES = ["pi00", "pi10", "pi01", "pi11", "early_tail"]


def calibrate(t, x):
    models = {}
    for d, count in zip(DAYS, [221, 242, 177, 217, 194, 209, 222]):
        r = x[x.day != d]
        assert set(r.day) == set(DAYS) - {d} and len(r) == count
        cal = read(OLD / f"cal{d}.npz")
        m = read(E28 / f"fit{d}.npz")
        for data in (cal, m):
            equal(data["origin"], r.index)
            equal(data["idx"], r.idx)
        equal(m["days"], r.day)
        sign = r.sign.values[:, None, None]
        e = directed(t[r.idx, 6:, :5], sign) - directed(cal["paths"], sign)
        p = weights(r.day.values)
        equal(m["p"], p)
        equal(m["x"], e[:, 1])
        equal(m["roll"], e[:, 9, 1])
        equal(m["w"], e[:, 9, 0] - e[:, 1, 0])
        assert abs(p @ m["xi"]) < EPS
        observed = np.column_stack([np.zeros(len(r)), e[:, 1, 0], e[:, 4, 0]])
        mu = p @ (e[:, 9, 0, None] - observed)
        np.testing.assert_allclose(
            mu[:2], [m["ubar"] + m["U"], m["U"]], atol=EPS, rtol=0
        )
        np.testing.assert_allclose(p @ observed + mu, mu[0], atol=EPS, rtol=0)
        models[d] = dict(mu=mu, p=p, xi=m["xi"], roll=m["roll"])
        lock(f"u{d}", origin=r.index, **models[d])
    return models


def pick(model, n, leaves, shift, targets, default):
    # The caller passes only the scalar correction at this window.
    yaw, roll = n[leaves, 9].T
    penalty = abs(roll[:, None] + model["roll"]) @ model["p"] * 0.25
    samples = yaw[:, None] + shift + model["xi"]
    cost = (
        abs(samples[:, None, :] - targets[None, :, None]) @ model["p"]
        + penalty[:, None]
    )
    assert np.isfinite(cost).all()
    tied = cost <= cost.min(0) + EPS
    return np.where(
        ((leaves[:, None] == default) & tied).any(0), default, leaves[tied.argmax(0)]
    )


def schedule(model, n, defaults, release, early, late, tail_only=False, repeat=False):
    # Group targets with identical executed prefixes. A closed window makes no call.
    mu = model["mu"]
    choice = np.empty_like(defaults)
    for group in np.unique(defaults // 2):
        mask = defaults // 2 == group
        leaves = np.arange(2 * group, 2 * group + 2)
        if len(n) == 8:
            leaves = np.r_[leaves, leaves + 4]
        shift = mu[0]
        if early and not tail_only:
            shift = release(1, leaves[0]) - n[leaves[0], 1, 0] + mu[1]
        choice[mask] = pick(model, n, leaves, shift, T[mask], defaults[mask])
    if late or tail_only:
        middle = choice % 4
        for h in np.unique(middle):
            mask = middle == h
            if repeat:
                shift = (
                    mu[0]
                    if not early
                    else release(1, 2 * (h // 2)) - n[2 * (h // 2), 1, 0] + mu[1]
                )
            else:
                step, slot = (4, 2) if late else (1, 1)
                shift = release(step, h) - n[h, step, 0] + mu[slot]
            choice[mask] = pick(
                model, n, np.array([h, h + 4]), shift, T[mask], defaults[mask]
            )
    return choice


FLAGS = [
    (False, False, False),
    (True, False, False),
    (False, True, False),
    (True, True, False),
    (True, False, True),
]


def select(models, p, z, f, y, indices, old=False):
    flags = FLAGS[:2] if old else FLAGS
    actions = np.empty((len(flags), 3, len(indices), len(T)), int)
    for j, i in enumerate(indices):
        for s in range(3):

            def release(step, h):
                assert step in (1, 4)
                return z[s + 1, j, h, step, 0] + (y[i, step, 0] - f[s + 1, i, step, 0])

            for k, flag in enumerate(flags):
                actions[k, s, j] = schedule(
                    models[p["day"][i]], z[0, j], p["leaf"][i], release, *flag
                )
    equal(actions % 4 // 2, np.broadcast_to(p["prefix"][indices], actions.shape))
    if not old:
        for a, b in [(0, 2), (1, 3), (0, 4)]:
            equal(actions[a] % 4, actions[b] % 4)
    return actions


def dataset():
    _, t, x, sub, p, z, f, y = source()
    sup = read(LOCAL / "support.npz")
    for key in ("origin", "idx", "day", "fid"):
        equal(sup[key], p[key])
    idx = np.flatnonzero(sup["keep"])
    extra = read(LOCAL / "extra.npz")
    equal(extra["origin"], sub.index[idx])
    all_z = np.concatenate([z[:, idx], extra["z"]], axis=2)
    equal(all_z[:, :, :4, :6], all_z[:, :, 4:, :6])
    equal(all_z[:, :, ::2, :3], all_z[:, :, 1::2, :3])
    return t, x, p, z, f, y, idx, all_z


def settle(z, f, y, actions):
    end = z[1:, :, :, 9] + (y[:, 9] - f[1:, :, 9])[:, :, None]
    loss = abs(end[..., 0, None] - T) + 0.25 * abs(end[..., 1, None])
    seed = np.arange(3)[:, None, None]
    origin = np.arange(len(y))[:, None]
    target = np.arange(len(T))

    def take(a):
        return loss[seed, origin, a, target]

    paid = take(actions)
    first = actions[0] % 4 // 2 * 2
    best = np.minimum.reduce(
        [take(first + l) for l in range(len(end[0, 0])) if l % 4 < 2]
    )
    return end, loss, paid, paid - best, paid - loss.min(2)


def main():
    t, x, p, z, f, y, idx, all_z = dataset()
    models = calibrate(t, x)
    old = select(models, p, z, f, y, np.arange(len(y)), True)
    equal(old, read(E28 / "choices.npz")["actions"][[2, 3]])
    actions = select(models, p, all_z, f, y, idx)
    lock("actions", actions=actions, old=old, origin=p["origin"][idx])
    _, _, _, oldk, oldj = settle(z, f, y, old)
    prev = read(E28 / "scores.npz")
    np.testing.assert_allclose(oldk, prev["K"][[1, 2]], rtol=0, atol=EPS)
    np.testing.assert_allclose(oldj, prev["J"][[2, 3]], rtol=0, atol=EPS)
    full = np.concatenate([actions, old[1:2, :, idx, :]], axis=0)
    end, loss, paid, K, J = settle(all_z, f[:, idx], y[idx], full)
    h = actions[1] % 4
    s = np.arange(3)[:, None, None]
    i = np.arange(len(idx))[:, None]
    a, b = [end[s, i, h + j] for j in [0, 4]]
    tail = np.minimum(
        loss[s, i, h, np.arange(len(T))], loss[s, i, h + 4, np.arange(len(T))]
    )
    V = paid[1] - tail
    middle = K[1] - V
    assert middle.min() >= -EPS and (K[1] - K[3] <= V + EPS).all()
    fact = []
    for j in idx:
        mu = models[p["day"][j]]["mu"]
        err = y[j, :, 0] - f[0, j, :, 0]
        fact.append((err[9] - err[[1, 4]] - mu[1:]) ** 2)
    lock(
        "scores",
        paid=paid,
        K=K,
        J=J,
        V=V,
        middle=middle,
        oldk=oldk,
        yaw=abs(a[..., 0] - b[..., 0]),
        roll=0.25 * abs(abs(a[..., 1]) - abs(b[..., 1])),
        fact=np.array(fact),
    )
    print("locked", actions.shape)


if __name__ == "__main__":
    main()
