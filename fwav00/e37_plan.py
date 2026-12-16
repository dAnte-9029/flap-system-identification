"""Only selected identities, N forecasts and same-fold calibration reach solve()."""
import numpy as np
from e27_solve import directed
from e37_data import read, lock, DAYS, same, LOCAL

GOALS = np.arange(5.0, 26.0)[:, None] + [-4, 4]
PAIRS = np.array([(k, l) for k in range(27) for l in range(27) if k // 9 == l // 9])
EPS = 1.0e-9


def costs(path, targets):
    # (..., leaf, time, coordinate) -> (..., leaf, target)
    yaw = path[..., 3:, 0, None]
    roll = abs(path[..., 3:, 1, None]) / 10
    z = np.maximum(abs(yaw - targets) / 2, roll)
    triples = np.maximum(np.maximum(z[..., :-2, :], z[..., 1:-1, :]), z[..., 2:, :])
    return triples.min(-2)


def objective(n, errors, p, goals):
    targets, idx = np.unique(np.sort(goals, axis=1), return_inverse=True)
    c = costs(n[None] + errors[:, None], targets).transpose(1, 2, 0)
    lo, hi = idx.reshape(-1, 2).T
    worst = np.maximum(c[PAIRS[:, 0, None], lo], c[PAIRS[:, 1, None], hi])
    return (worst <= 1) @ p, worst @ p


def winners(prob, loss):
    good = prob >= prob.max(0) - EPS
    tied = np.where(good, loss, np.inf)
    return (tied <= tied.min(0) + EPS).argmax(0)


def short_objective(n, errors, p, goals):
    return objective(n[:, :10], errors[:, :10], p, goals)


def solve(n, errors, p, goals):
    prob, loss = map(
        np.stack,
        zip(short_objective(n, errors, p, goals), objective(n, errors, p, goals)),
    )
    assert (prob[0] <= prob[1] + EPS).all()
    ids = np.stack(
        [winners(prob[j], loss[j]) for j in (0, 1)]
        + [winners(prob.mean(0), loss.mean(0))]
    )
    selected = PAIRS[ids]
    pairs = np.where(
        (goals[:, 0] > goals[:, 1])[None, :, None], selected[:, :, ::-1], selected
    )
    return (
        pairs,
        prob[:, ids, np.arange(len(goals))],
        loss[:, ids, np.arange(len(goals))],
    )


def forecasts():
    data = read("data")
    gate = read("support")
    same(gate["origin"], data["origin"])
    n = np.empty((len(gate["keep"]), 27, 15, 2))
    for d in DAYS:
        with np.load(LOCAL / f"paths{d}.npz") as f:
            rows = f["rows"]
            same(rows, np.flatnonzero((data["day"] == d) & data["full"] & data["S"]))
            n[rows] = directed(f["paths"][:, 0], data["sign"][rows, None, None, None])
    i = gate["keep"]
    return data["origin"][i], data["day"][i], n[i].copy()


def main():
    origin, days, n = forecasts()
    chosen = np.empty((len(n), 3, 21, 2), int)
    probs = np.empty((len(n), 2, 3, 21))
    losses = np.empty_like(probs)
    for d in DAYS:
        cal = read(f"cal{d}")
        assert cal["valid"].all()
        for i in np.flatnonzero(days == d):
            chosen[i], probs[i], losses[i] = solve(
                n[i], cal["residual"], cal["p"], GOALS
            )
        print("N plans", d, sum(days == d), flush=True)
    same(chosen[..., 0] // 9, chosen[..., 1] // 9)
    lock("choices", origin=origin, day=days, pair=chosen, prob=probs, loss=losses)


if __name__ == "__main__":
    main()
