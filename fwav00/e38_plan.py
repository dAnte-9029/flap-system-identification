"""Fit B and five backwards stopping decisions using N calibration only."""
import json
from itertools import product
import numpy as np
from e37_data import read, DAYS, same
from e38_replay import get, save, OUT

TARGET = np.arange(5.0, 26.0)[:, None] + [-4, 4]
PAIRS = np.array(
    [(a * 12 + i, a * 12 + j) for a, i, j in product(range(3), range(12), range(12))]
)
EPS = 1e-9
WAIT, STOP, CUT = 0, 1, 2


def best(y, c):
    feasible = y >= y.max(-1, keepdims=True) - EPS
    return feasible & (c <= np.where(feasible, c, np.inf).min(-1, keepdims=True) + EPS)


def baseline(n, e, p, targets):
    goal, inverse = np.unique(np.sort(targets, axis=1), return_inverse=True)
    z = n[:, None, -3:] + e[None, :, -3:]
    cost = np.maximum(abs(z[..., 0, None] - goal) / 2, abs(z[..., 1, None]) / 10).max(2)
    lo, hi = inverse.reshape(-1, 2).T

    def pairs(v):
        m = np.einsum("lhg,h->gl", v, p)
        return (m[lo][:, PAIRS[:, 0]] + m[hi][:, PAIRS[:, 1]]) / 2

    win = best(pairs(cost <= 1), pairs(cost)).argmax(1)
    b = PAIRS[win]
    return np.where((targets[:, 0] > targets[:, 1])[:, None], b[:, ::-1], b)


def learn(x, c, p):
    # branch x scenario x decision. Sorted suffix sums implement x >= theta.
    m, h, _ = x.shape
    kind = np.zeros((m, 5), int)
    theta = np.zeros((m, 5))
    future = c[..., 5].copy()
    i = np.arange(m)[:, None]
    for j in reversed(range(5)):
        now = c[..., j]
        order = x[..., j].argsort(1, kind="stable")[:, ::-1]
        v = x[i, order, j]
        mid = (v[:, 1:] + v[:, :-1]) / 2

        def sums(a, b):
            start = (b @ p)[:, None]
            change = ((a.astype(float) - b) * p)[i, order]
            return np.hstack(
                [start, (a @ p)[:, None], start + np.cumsum(change, axis=1)[:, :-1]]
            )

        y = sums(now <= 1, future <= 1)
        loss = sums(now, future)
        y[:, 2:][v[:, 1:] == v[:, :-1]] = -np.inf
        good = best(y, loss)
        priority = np.lexsort((mid, abs(mid)), axis=1) + 2
        rank = np.column_stack([np.zeros(m, int), np.ones(m, int), priority])
        winner = rank[np.arange(m), good[i, rank].argmax(1)]
        kind[:, j] = np.minimum(winner, CUT)
        theta[:, j] = np.where(
            winner < 2, 0, mid[np.arange(m), np.maximum(0, winner - 2)]
        )
        stop = (winner[:, None] == STOP) | (
            (winner[:, None] >= CUT) & (x[..., j] >= theta[:, j, None])
        )
        future = np.where(stop, now, future)
    return kind, theta, future


def execute(current, n, target, kind, theta):
    # n: branch x exit x time x coordinate. Only request active observations.
    out = np.full(len(n), 5)
    for j in range(5):
        i = np.flatnonzero(out == 5)
        if not len(i):
            break
        x = current(i, j + 3) - n[i, j, j + 3, 0] + n[i, j, 12:, 0].mean(1) - target[i]
        stop = (kind[i, j] == STOP) | ((kind[i, j] == CUT) & (x >= theta[i, j]))
        out[i[stop]] = j
    return out


def solve(n, e, p):
    b = baseline(n, e, p, TARGET)
    same(b, baseline(n, e, p, TARGET[:, ::-1])[:, ::-1])
    goals = TARGET.ravel()
    block = n.reshape(6, 6, 15, 2)[b.ravel() // 6]
    z = block[:, None, :, -3:] + e[None, :, None, -3:]
    c = np.maximum(
        abs(z[..., 0] - goals[:, None, None, None]) / 2, abs(z[..., 1]) / 10
    ).max(-1)
    j = np.arange(5)
    obs = block[:, None, 5, 3:8, 0] + e[None, :, 3:8, 0]
    x = (
        obs
        - block[:, None, j, j + 3, 0]
        + block[:, None, :5, 12:, 0].mean(-1)
        - goals[:, None, None]
    )
    kind, theta, future = learn(x, c, p)
    out = np.full(future.shape, 5)
    for k in j:
        stop = (kind[:, k, None] == STOP) | (
            (kind[:, k, None] == CUT) & (x[..., k] >= theta[:, k, None])
        )
        out[(out == 5) & stop] = k
    same(np.take_along_axis(c, out[..., None], axis=2)[..., 0], future)
    pi = np.stack([(out == k) @ p for k in range(6)], axis=1)
    np.testing.assert_allclose(pi.sum(1), 1, atol=1e-12)
    scores = np.einsum("mhr,h->mr", c <= 1, p)
    a = (future <= 1) @ p
    assert np.all(a + 1e-8 >= scores.max(1))
    return (
        b.ravel(),
        kind,
        theta,
        pi,
        out,
        a,
        scores[np.arange(len(goals)), b.ravel() % 6],
    )


def main():
    common = get("common")
    args = dict(
        deadline_s=3,
        step_s=0.2,
        exit_indices=list(range(5, 11)),
        observation_lag=1,
        targets=TARGET.tolist(),
        terminal_points=[13, 14, 15],
        tolerance_deg=[2, 10],
        tie=EPS,
        constants=dict(wait=WAIT, stop=STOP, cut=CUT),
        primary="offset G",
        threshold=0.01,
        positive_days=5,
        all_deleted_positive=True,
        raw_positive=True,
    )
    save("settings", config=json.dumps(args, sort_keys=True))
    (OUT / "policy.json").write_text(json.dumps(args, indent=2) + "\n")
    for d in DAYS:
        rows = common["day"] == d
        cal = read(f"cal{d}")
        results = [solve(n, cal["residual"], cal["p"]) for n in common["n"][rows]]
        if results:
            save(
                f"policy{d}",
                origin=common["origin"][rows],
                **dict(
                    zip(
                        ["b", "kind", "theta", "pi", "out", "A", "B"],
                        map(np.stack, zip(*results)),
                    )
                ),
            )
        print("locked", d, len(results), flush=True)


if __name__ == "__main__":
    main()
