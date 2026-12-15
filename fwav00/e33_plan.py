"""N-only, target-order invariant planning. No scenario-dependent suffix choices."""
import numpy as np
import pandas as pd
from e27_solve import metadata, directed, DAYS
from e32_eval import CAL, LOCAL as E32, COUNTS, weights, read
from e33_replay import LOCAL, same, lock

CENTERS = np.arange(5.0, 26.0)
EPS = 1e-9


def calibration(t, x):
    banks = {}
    for d, count in zip(DAYS, COUNTS):
        r = x[x.day != d]
        assert len(r) == count and set(r.day) == set(DAYS) - {d}
        b = read(E32 / f"bank{d}.npz")
        cal = read(CAL / f"cal{d}.npz")
        for v in (b, cal):
            same(v["origin"], r.index)
            same(v["idx"], r.idx)
        sign = r.sign.values[:, None, None]
        err = directed(t[r.idx, 6:, :5], sign) - directed(cal["paths"], sign)
        same(b["days"], r.day)
        same(b["p"], weights(r.day.values))
        same(b["q"], err[:, 9, 1])
        e = err[:, [4, 9], 0]
        same(b["inc"], np.stack([e, e - err[:, 1, 0, None]]))
        banks[d] = (b["p"], np.column_stack([b["inc"][0, :, 1], b["q"]]))
    return banks


def best(prob, cost):
    # Candidate axis is already in lexical order.
    tied = prob >= prob.max(-1, keepdims=True) - EPS
    c = np.where(tied, cost, np.inf)
    return (c <= c.min(-1, keepdims=True) + EPS).argmax(-1)


def plan(n, bank, targets):
    p, error = bank
    yaw, roll = (n[:, None, :] + error).transpose(2, 0, 1)
    lo, hi = np.sort(targets, axis=1).T

    def z(goal):
        return np.maximum(abs(yaw - goal[:, None, None]) / 2, abs(roll) / 10)

    mid = z((lo + hi) / 2)
    a = best((mid <= 1) @ p, mid @ p) // 9
    minus, plus = [z(g).reshape(len(g), 3, 9, 1, -1) for g in (lo, hi)]
    worst = np.maximum(minus, plus.swapaxes(2, 3)).reshape(len(lo), 3, 81, -1)
    prob = (worst <= 1) @ p
    cost = worst @ p
    win = best(prob, cost)
    row = np.arange(len(lo))
    idx = (row[:, None], np.arange(3), win)
    prefix = np.stack([best(prob[idx], cost[idx]), a])
    w = win[row, prefix]
    pair = prefix[:, :, None] * 9 + np.stack([w // 9, w % 9], axis=-1)
    reverse = targets[:, 0] > targets[:, 1]
    pair[:, reverse] = pair[:, reverse, ::-1].copy()
    return pair, prob[row, prefix, w]


def endpoints(sub, seeds):
    paths = pd.concat([pd.read_pickle(LOCAL / f"paths{d}.pkl") for d in DAYS])
    paths = paths[paths.seed.isin(seeds) & paths.origin.isin(sub.index)]
    for key in ["idx", "day", "sign", "fid"]:
        same(paths[key], sub.loc[paths.origin, key])
    paths = paths.set_index(["origin", "seed", "leaf"], verify_integrity=True)
    order = pd.MultiIndex.from_product([sub.index, seeds, range(27)])
    raw = np.stack(paths.loc[order, "path"])[:, 9].reshape(len(sub), len(seeds), 27, 5)
    return directed(raw, sub.sign.values[:, None, None, None])


def selected():
    _, t, x, sub = metadata()
    sup = read(LOCAL / "support.npz")
    same(sub.index, sup["origin"])
    for k in ["idx", "day", "sign", "fid"]:
        same(sub[k], sup[k])
    return t, x, sub[sup["keep"]]


def main():
    t, x, sub = selected()
    banks = calibration(t, x)
    n = endpoints(sub, [0])[:, 0]
    goals = CENTERS[:, None] + [-4, 4]
    pairs = []
    probs = []
    for end, d in zip(n, sub.day):
        pair, prob = plan(end, banks[d], goals)
        reverse, rprob = plan(end, banks[d], goals[:, ::-1])
        same(pair, reverse[:, :, ::-1])
        same(prob, rprob)
        same(pair[:, :, 0] // 9, pair[:, :, 1] // 9)
        common = pair[0, :, 0] // 9 == pair[1, :, 0] // 9
        same(pair[0, common], pair[1, common])
        pairs.append(pair)
        probs.append(prob)
    lock("plans", origin=sub.index, n=n, pairs=pairs, prob=probs)


if __name__ == "__main__":
    main()
