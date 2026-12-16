"""Independent rolling minimax planner and masked-input replay of decisions."""
import numpy as np
import pandas as pd
from e21_support import LIMIT
from e37_data import DAYS, read, same, OUT, load
from e37_plan import solve, short_objective, winners, GOALS, PAIRS
from e37_replay import plans

errors = []


def close(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-9, equal_nan=False)
    errors.append(abs(x - y).max())


def verify_support(a, d, t, df, paths):
    rows = paths["rows"]
    ref = a["t"][rows, :6]
    cmds = np.stack([plans(h) for h in ref])
    lev = cmds[..., 0] / ref[:, None, None, 5, 5] * 2
    close(lev[:, :, 10:], np.maximum(0, lev[:, :, 9:10] - np.arange(1, 6)))
    for i, triple in enumerate(paths["triple"]):
        assert len(set(triple)) == 3
        for g, idx in enumerate(triple):
            assert df.at[idx, "day"] != d and df.at[idx, "mode"] == 3
            assert t[idx, 5, 5] * ref[i, 5, 5] > 0
            assert (abs(t[idx, 6:8, 5:] - cmds[i, 9 * g, 1:3]) <= LIMIT[6:9]).all()
    z = paths["paths"]
    x = np.concatenate(
        [np.broadcast_to(ref[:, None, None, 4:6, :5], (*z.shape[:3], 2, 5)), z], axis=3
    )
    lo, hi = load(f"fit{d}")["bounds"]
    assert (
        np.isfinite(z).all()
        and (z[..., 2] > 0).all()
        and (abs(z[..., :2]) < np.pi / 2).all()
    )
    assert ((z[..., :4] >= lo) & (z[..., :4] <= hi)).all()
    for j in range(1, 15):
        idx, b = np.moveaxis(paths["witness"][..., j - 1, :], -1, 0)
        assert (
            (idx >= 0).all()
            and (df.day.values[idx] != d).all()
            and (df["mode"].values[idx] == 3).all()
        )

        def features(cur, prev, u, last):
            return np.concatenate(
                [cur[..., :4], (cur - prev)[..., [0, 4]], u, last], -1
            )

        donors = features(
            t[idx, b + 5, :5], t[idx, b + 3, :5], t[idx, b + 5, 5:], t[idx, b + 4, 5:]
        )
        u = np.broadcast_to(cmds[:, None], (*z.shape[:3], 15, 3))
        query = features(
            x[..., j + 1, :], x[..., j - 1, :], u[..., j, :], u[..., j - 1, :]
        )
        assert (abs(donors - query) <= LIMIT).all()


def enumerate_scores(n, err, p):
    # Enumerate targets, then scan the running best three-point cost.
    targets = np.arange(1, 30)
    cost = np.full((len(p), 27, len(targets)), np.inf)
    outcomes = []
    pairs = np.array(
        [(9 * a + l, 9 * a + r) for a in range(3) for l in range(9) for r in range(9)]
    )
    queue = []
    for j in range(3, 15):
        step = n[None, :, j] + err[:, None, j]
        queue.append(
            np.maximum(
                abs(step[..., 0, None] - targets) * 0.5, abs(step[..., 1, None]) / 10
            )
        )
        if len(queue) >= 3:
            cost = np.minimum(cost, np.maximum.reduce(queue))
            queue.pop(0)
        if j in (9, 14):
            worst = np.maximum(cost[:, pairs[:, 0], :21], cost[:, pairs[:, 1], 8:])
            outcomes.append(
                np.stack(
                    [
                        np.einsum("r,rkt->kt", p, worst <= 1),
                        np.einsum("r,rkt->kt", p, worst),
                    ]
                )
            )
    picked = []
    for prob, loss in [*outcomes, np.mean(outcomes, axis=0)]:
        indices = []
        for a, b in zip(prob.T, loss.T):
            good = np.flatnonzero(a.max() - a <= 1e-9)
            indices.append(next(k for k in good if b[k] - b[good].min() <= 1e-9))
        picked.append(indices)
    chosen = np.array(picked)
    return pairs[chosen], np.stack([v[:, chosen, np.arange(21)] for v in outcomes])


def main():
    a = read("data")
    selected = read("choices")
    df, t, _ = load("data")
    extrap = pd.read_csv(OUT / "extrapolation.csv").set_index(["day", "model"])
    witnesses = 0
    for d in DAYS:
        paths, fact, cal = [read(f"{k}{d}") for k in ("paths", "facts", "cal")]
        verify_support(a, d, t, df, paths)
        witnesses += paths["witness"][..., 0].size
        truth = np.degrees(a["t"][fact["rows"], 6:, :5][..., [4, 0]])
        pred = np.degrees(fact["paths"][..., [4, 0]])
        increments = truth[:, 10:] - truth[:, 9:10]
        residual = pred[:, :, 10:] - pred[:, :, 9:10] - increments[:, None]
        gain = np.mean(np.sum((increments / [2, 10]) ** 2, axis=-1)) - np.mean(
            np.sum((residual / [2, 10]) ** 2, axis=-1), axis=(0, 2)
        )
        close(
            np.r_[gain, gain[1:].mean()],
            extrap.loc[d].loc[["N", "P17", "P29", "P43", "P"], "gain"],
        )
        for j, ix in enumerate(paths["rows"]):
            i = np.flatnonzero(selected["origin"] == a["origin"][ix])[0]
            all_paths = paths["paths"][j].copy()
            all_paths[1:] = np.nan
            n = np.rad2deg(all_paths[0][..., [4, 0]]) * a["sign"][ix]
            p, err = cal["p"], cal["residual"]
            pair, metric = enumerate_scores(n, err, p)
            same(pair, selected["pair"][i])
            close(metric[:, 0], selected["prob"][i])
            close(metric[:, 1], selected["loss"][i])
            rev, prob, loss = solve(n, err, p, GOALS[:, ::-1])
            same(rev, pair[:, :, ::-1])
            close(prob, metric[:, 0])
            close(loss, metric[:, 1])
            n[:, 10:] = np.nan
            masked = err.copy()
            masked[:, 10:] = np.nan
            same(PAIRS[winners(*short_objective(n, masked, p, GOALS))], pair[0])
        print("checked", d, flush=True)
    from e37_data import lock

    lock("plan_check", max_error=max(errors), witnesses=witnesses)


if __name__ == "__main__":
    main()
