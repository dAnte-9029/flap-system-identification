"""E32 frozen-U lookahead. Planning, execution and hindsight are separate phases."""
import numpy as np
from e31_eval import (
    dataset,
    settle,
    CAL,
    E30,
    LOCAL as E31,
    OUT as REF,
    NAMES as PRIOR,
    T,
    EPS,
    DAYS,
    SEEDS,
    directed,
    weights,
    read,
    equal,
    close,
)

LOCAL = E30.with_name("fwav00-e32")
OUT = REF.with_name("diagnostics_e32")
NAMES = ["C0", "C1", "R0", "R1", "W"] + PRIOR
COUNTS = [221, 242, 177, 217, 194, 209, 222]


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


def calibration(t, x):
    banks = {}
    for d, count in zip(DAYS, COUNTS):
        r = x[x.day != d]
        assert len(r) == count and set(r.day) == set(DAYS) - {d}
        assert (r["mode"] == 3).all() and 26 not in set(r.fid)
        cal = read(CAL / f"cal{d}.npz")
        u = read(E30 / f"u{d}.npz")
        equal(r.index, cal["origin"])
        equal(r.index, u["origin"])
        equal(r.idx, cal["idx"])
        sign = r.sign.values[:, None, None]
        e = directed(t[r.idx, 6:, :5], sign) - directed(cal["paths"], sign)
        p = u["p"]
        equal(p, weights(r.day.values))
        equal(e[:, 9, 1], u["roll"])
        inc = np.stack([e[:, [4, 9], 0], e[:, [4, 9], 0] - e[:, 1, 0, None]])
        for slot, v in enumerate(inc):
            close(p @ v[:, 1], u["mu"][slot])
            close(p @ (v[:, 1] - v[:, 0]), u["mu"][2])
        lock(
            f"bank{d}",
            origin=r.index,
            idx=r.idx,
            days=r.day,
            inc=inc,
            p=p,
            q=e[:, 9, 1],
        )
        order = np.argsort(u["xi"])
        xi = u["xi"][order]
        prob = p[order]
        u["cdf"] = (xi, np.r_[0.0, np.cumsum(prob)], np.r_[0.0, np.cumsum(prob * xi)])
        banks[d] = (inc, u)
    return banks


def late(u, h, end, delta, targets, default):
    """Vectorized E30 pick on two leaves. No outer scenario identity or outcome."""
    xi, mass, moment = u["cdf"]

    def expected(k):
        y = targets - (end[k, 0] + np.asarray(delta)[..., None] + u["mu"][2])
        cut = np.searchsorted(xi, y)
        yaw = y * (2 * mass[cut] - mass[-1]) + moment[-1] - 2 * moment[cut]
        return yaw + 0.25 * (abs(end[k, 1] + u["roll"]) @ u["p"])

    return best_leaf(h, expected(0), expected(1), default)


def best_leaf(h, left, right, default):
    return np.where(
        (right < left - EPS) | ((abs(right - left) <= EPS) & (default == h + 4)),
        h + 4,
        h,
    )


def middle(qc, qr, default):
    first = 2 * (default // 2)
    hc = np.where(
        abs(qc[:, 1] - qc[:, 0]) <= EPS, default, first + (qc[:, 1] < qc[:, 0])
    )
    hr = np.where(abs(qr[:, 1] - qr[:, 0]) <= EPS, hc, first + (qr[:, 1] < qr[:, 0]))
    return hc, hr


def plan(inc, u, base, end, delta, targets, default):
    # Both middle segments see the same late innovations, before pairing to outcomes.
    d1 = delta + inc[:, 0]
    future = [late(u, base + k, end[k], d1, targets, default) for k in range(2)]
    d2 = delta + inc[:, 1]
    a = np.empty((len(targets), 2), int)
    qc = np.empty_like(a, dtype=float)
    qr = np.empty_like(qc)
    for k in range(2):
        h = base + k
        costs = np.array(
            [
                abs((yaw + d2)[:, None] - targets)
                + 0.25 * abs(roll + u["roll"][:, None])
                for yaw, roll in end[k]
            ]
        )
        left, right = [u["p"] @ v for v in costs]
        a[:, k] = best_leaf(h, left, right, default)
        qc[:, k] = np.where(a[:, k] == h, left, right)
        qr[:, k] = u["p"] @ np.where(future[k] == h, costs[0], costs[1])
    hc, hr = middle(qc, qr, default)
    return a, qc, qr, hc, hr


def early(p, n, banks, release):
    # Slot 0 is W, slots 1..3 are the three early observation experiments.
    shape = (4, len(p["day"]), len(T))
    a = np.full((*shape, 2), -1, int)
    qc = np.full_like(a, np.nan, dtype=float)
    qr = qc.copy()
    hc = np.full(shape, -1)
    hr = hc.copy()
    for slot in range(4):
        for i, d in enumerate(p["day"]):
            inc, u = banks[d]
            for group in np.unique(p["prefix"][i]):
                base = 2 * group
                m = p["prefix"][i] == group
                delta = (
                    0.0 if slot == 0 else release(slot - 1, i, base) - n[i, base, 1, 0]
                )
                pair = base + np.array([[0, 4], [1, 5]])
                result = plan(
                    inc[int(slot > 0)],
                    u,
                    base,
                    n[i, pair, 9],
                    delta,
                    T[m],
                    p["leaf"][i, m],
                )
                for dest, value in zip([a, qc, qr, hc, hr], result):
                    dest[slot, i, m] = value
    assert np.isfinite(qc).all() and np.isfinite(qr).all()
    equal(a % 4, np.broadcast_to(2 * p["prefix"][..., None] + np.arange(2), a.shape))
    for h in (hc, hr):
        equal(h // 2, np.broadcast_to(p["prefix"], shape))
    return dict(a=a, qc=qc, qr=qr, hc=hc, hr=hr)


def fixed(a, h):
    return np.take_along_axis(a, (h % 2)[..., None], -1)[..., 0]


def execute(hs, p, n, banks, release):
    # Each schedule releases only the yaw for its own chosen middle.
    decisions = np.full_like(hs, -1)
    for r, hgrid in enumerate(hs):
        for s, grid in enumerate(hgrid):
            for i, d in enumerate(p["day"]):
                for h in np.unique(grid[i]):
                    m = grid[i] == h
                    delta = release(s, i, h) - n[i, h, 4, 0]
                    decisions[r, s, i, m] = late(
                        banks[d][1],
                        h,
                        n[i, [h, h + 4], 9],
                        delta,
                        T[m],
                        p["leaf"][i, m],
                    )
    equal(decisions % 4, hs)
    for j in range(len(hs)):
        for k in range(j):
            same = hs[j] == hs[k]
            equal(decisions[j][same], decisions[k][same])
    return decisions


def main():
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    t, x, p, _, f, y, idx, z = dataset()
    equal(idx, np.arange(147))
    equal(np.unique(p["day"], return_counts=True)[1], [11, 1, 44, 24, 34, 25, 8])
    assert len(set(p["fid"])) == 30 and SEEDS == [17, 29, 43]
    banks = calibration(t, x)

    def first(s, i, h):
        return z[s + 1, i, h, 1, 0] + (y[i, 1, 0] - f[s + 1, i, 1, 0])

    res = early(p, z[0], banks, first)
    lock("middle", origin=p["origin"], **res)
    hc, hr, a = res["hc"][1:], res["hr"][1:], res["a"][1:]
    hw = np.broadcast_to(res["hr"][0], hc.shape)

    def second(s, i, h):
        return z[s + 1, i, h, 4, 0] + (y[i, 4, 0] - f[s + 1, i, 4, 0])

    c1, r1, w = execute(np.stack([hc, hr, hw]), p, z[0], banks, second)
    actions = np.stack([fixed(a, hc), c1, fixed(a, hr), r1, w])
    equal(actions[4] % 4, hw)
    lock("actions", actions=actions, origin=p["origin"])
    # Only now inspect alternatives and actual terminal outcomes.
    ha = hc ^ 1
    alt0 = fixed(a, ha)
    alt1 = execute(ha[None], p, z[0], banks, second)[0]
    old = read(E31 / "choices.npz")
    equal(old["origin"], p["origin"])
    equal(old["actions"][:5], read(E30 / "actions.npz")["actions"])
    combined = np.concatenate([actions, old["actions"]])
    equal(combined % 4 // 2, np.broadcast_to(p["prefix"], combined.shape))
    _, cost, paid, K, J = settle(z, f, y, combined)
    prev = read(E31 / "scores.npz")
    close(K[5:], prev["K"])
    close(J[5:], prev["J"])

    def take(leaf):
        return cost[
            np.arange(3)[:, None, None],
            np.arange(len(idx))[:, None],
            leaf,
            np.arange(len(T)),
        ]

    g0, g1 = paid[0] - take(alt0), paid[1] - take(alt1)
    switch = hc != hr
    close(K[0] - K[2], switch * g0)
    close(K[1] - K[3], switch * g1)
    predicted = fixed(res["qr"][1:], hc) - fixed(res["qr"][1:], hr)
    lock(
        "scores",
        K=K,
        J=J,
        cost=cost,
        alt0=alt0,
        alt1=alt1,
        g0=g0,
        g1=g1,
        switch=switch,
        predicted=predicted,
    )
    print("Locked", actions.shape, "changed middle", switch.sum())


if __name__ == "__main__":
    main()
