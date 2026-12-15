"""Independently check frozen inputs, whitened scores and endpoint decisions."""
import json
import numpy as np
import pandas as pd
from e26_prepare import (
    LOCAL,
    OLD,
    OUT,
    SEEDS,
    DAYS,
    frozen,
    close,
    load,
    weights,
    old_rates,
    ids,
)
from e25_trial import score as e25_score


def z(p, t, rows):
    # Differentiate physical states before direction and unit conversion.
    start = t[rows.idx, 5, :5]
    delta = np.diff(np.concatenate([start[:, None], p], axis=1), axis=1)
    return (
        np.degrees(np.column_stack([delta[:, :, 4], delta[:, :, 0]]))
        * rows.sign.to_numpy()[:, None]
    )


def calibrations(x, t, blocks):
    stats = pd.read_csv(OUT / "calibration.csv").set_index(
        ["day", "held"], verify_integrity=True
    )
    matrices = {}
    for d in blocks.day.unique():
        rows = x.loc[
            [
                i
                for i, r in x.iterrows()
                if r["mode"] == 3 and r.day != d and r.fid not in set(blocks.fid)
            ]
        ]
        with np.load(LOCAL / f"calibration{d}.npz") as cal:
            np.testing.assert_array_equal(cal["ids"], rows.index)
            np.testing.assert_array_equal(cal["idx"], rows.idx)
            assert set(rows.idx) <= set(load(f"fit{d}")["train"])
            paths = cal["paths"]
        assert paths.shape == (4, len(rows), 10, 5) and np.isfinite(paths).all()
        for j, s in enumerate(SEEDS, 1):
            mean = np.average(np.delete(paths, j, 0), axis=0, weights=[2, 1, 1])
            err = z(t[rows.idx, 6:, :5], t, rows) - z(mean, t, rows)
            S = np.mean(err[:, :, None] * err[:, None, :], 0)
            mu = S.diagonal().mean()
            alpha = np.mean(np.square(S))
            den = (len(rows) + 1) * (alpha - mu**2 / 20)
            rho = min(1.0, (alpha + mu**2) / den) if den > 0 else 1.0
            C = S + rho * (mu * np.eye(20) - S)
            record = stats.loc[d, s]
            assert (record.rows, record.flights) == (len(rows), rows.fid.nunique())
            close([rho, np.linalg.cond(C)], [record.rho, record.condition])
            matrices[d, s] = C
    return matrices


def choices(v):
    return np.where(abs(v) <= 1e-9, 0, np.sign(v))


def orthogonal(v, b):
    norm = b @ b
    return v if not norm else v - (v @ b)[..., None] * b / norm


def whiten(C, g, r):
    L = np.linalg.cholesky(C)
    # Each row in r is one assignment for this event.
    v = np.r_[g[:10], np.zeros(10)]
    v0, b0 = np.linalg.solve(L, np.stack([v, g - v], 1)).T
    white = np.linalg.solve(L, r.T).T
    joint = white @ (v0 + b0)
    q = orthogonal(white, b0) @ orthogonal(v0, b0)
    h = white[:, :10] @ v0[:10]
    return np.stack([h, joint, q])


def verify_trials(x, t, paths, blocks):
    old = pd.read_pickle(OLD / "blocks.pkl")
    assert len(blocks) == blocks.fid.nunique() == 12 and set(old.fid).isdisjoint(
        blocks.fid
    )
    assert [sum(blocks.day == d) for d in DAYS] == [2, 0, 3, 3, 2, 2, 0]
    sub = x.loc[blocks[["i", "k"]].to_numpy().flatten()]
    assert sub.index.nunique() == 24 and all(sub.S) and (sub["mode"] == 3).all()
    matrices = calibrations(x, t, blocks)

    def get(s, k):
        return z(
            np.stack([paths[i, ("P" if s else "N") + k, s].path for i in sub.index]),
            t,
            sub,
        )

    table = pd.read_csv(OUT / "scenarios.csv").set_index(
        ["readout", "scale", "held", "source"], verify_integrity=True
    )
    assert len(table) == 96
    rates = {}
    errors = []
    invariance = []
    base_arms = None
    for held in SEEDS:
        other = [s for s in SEEDS if s != held]
        midpoint = lambda k: (2 * get(0, k) + get(other[0], k) + get(other[1], k)) / 4
        diff = lambda s: get(s, "B") - get(s, "A")
        c = (midpoint("A") + midpoint("B")) / 2
        n, p, ps = diff(0), np.mean([diff(s) for s in other], axis=0), diff(held)
        e = z(t[sub.idx, 6:, :5], t, sub) - midpoint("F")
        C = np.stack([matrices[d, held] for d in sub.day])
        g = n - p
        b = g.copy()
        b[:, :10] = 0
        with np.load(LOCAL / f"fixed{held}.npz") as fixed:
            np.testing.assert_array_equal(fixed["ids"], sub.index)
            for k, v in dict(c=c, C=C, n=n, p=p, ps=ps).items():
                close(v, fixed[k])
            w = fixed["w"]
        close(np.sum(w[3] * b, axis=1), 0)
        for mat, gap, h in zip(C, g, w[1]):
            diag = mat.copy()
            diag[:10, 10:] = 0
            diag[10:, :10] = 0
            close(weights(diag, gap)[3], h)
            no_roll = gap.copy()
            no_roll[10:] = 0
            close(weights(mat, no_roll)[3], np.linalg.solve(mat, no_roll))
        for scale in [1.0, 1.5]:
            pure = {}
            for source in ["NN", "PP", "NP", "PN"]:
                with np.load(LOCAL / f"trial{held}_{scale}_{source}.npz") as f:
                    a, obs, scores = f["a"], f["obs"], f["scores"]
                if base_arms is None:
                    base_arms = a
                    assert a.shape == (4096, 24) and len(np.unique(a, axis=0)) == 4096
                    assert set(np.unique(a)) == {-1, 1} and not a.sum(0).any()
                    np.testing.assert_array_equal(a[:, ::2], -a[:, 1::2])
                np.testing.assert_array_equal(a, base_arms)
                truth = np.where(np.repeat(np.array(list(source)) == "N", 10), n, ps)
                close(obs, c + scale * e + a[..., None] * truth / 2)
                q = 2 * a[..., None] * (obs - c)
                close(q.mean(0), truth)
                r = q - (n + p) / 2
                y = lambda arr: np.cumsum(arr[..., :10], -1)
                h0 = e25_score(a, y(obs), y(c), y(n), y(p))["time"]
                independent = np.vstack(
                    [
                        h0,
                        sum(
                            whiten(mat, gap, r[:, i])
                            for i, (mat, gap) in enumerate(zip(C, g))
                        ),
                    ]
                )
                close(independent, scores)
                np.testing.assert_array_equal(choices(independent), choices(scores))
                errors.append(abs(independent - scores).max(axis=1))
                altered = r + np.linspace(-5, 7, 24)[None, :, None] * a[..., None] * b
                changed = (altered * w[3]).sum((1, 2))
                close(changed, scores[3])
                np.testing.assert_array_equal(choices(changed), choices(scores[3]))
                invariance.append(abs(changed - scores[3]).max())
                if source[0] in pure:
                    np.testing.assert_array_equal(pure[source[0]], scores[:2])
                else:
                    pure[source[0]] = scores[:2]
                for key, v in zip(["H0", "H", "J", "Q"], independent):
                    correct = choices(v) * (1 if source[0] == "N" else -1)
                    record = table.loc[key, scale, held, source]
                    assert (record.assignments, record.wins, record.ties) == (
                        4096,
                        sum(correct == 1),
                        sum(correct == 0),
                    )
                    rate = (1 + correct.mean()) / 2
                    close(rate, record.rate)
                    rates.setdefault((key, scale, source[0] == source[1]), []).append(
                        rate
                    )
    worst = {}
    for r in pd.read_csv(OUT / "worst.csv").itertuples():
        same, cross = [min(rates[r.readout, r.scale, k]) for k in [True, False]]
        close([r.same, r.cross, r.W], [same, cross, min(same, cross)])
        worst[r.readout, r.scale] = min(same, cross)
    delta = [
        100 * (worst["Q", l] - max(worst["H", l], worst["H0", l])) for l in [1, 1.5]
    ]
    return dict(
        delta_pp=delta,
        score_max_abs=dict(zip(["H0", "H", "J", "Q"], np.max(errors, 0).tolist())),
        shift_max_abs=float(max(invariance)),
        choices=len(table) * 4096,
        absolute={
            k: bool(worst[k, 1] >= 0.8 and worst[k, 1.5] >= 0.7)
            for k in ["H0", "H", "Q"]
        },
        relative=bool(delta[0] >= 5 and delta[1] >= 0),
    )


def verify_value(x, paths):
    sub = x[x.S & (x["mode"] == 3)]

    def endpoints(s):
        return np.array(
            [
                [
                    np.rad2deg(paths[i, ("P" if s else "N") + k, s].path[-1, [4, 0]])
                    * sub.at[i, "sign"]
                    for k in "AB"
                ]
                for i in sub.index
            ]
        )

    n = endpoints(0)
    target = np.linspace(0.0, 30.0, 121)
    saved = np.load(LOCAL / "regret.npz")
    np.testing.assert_array_equal(saved["ids"], sub.index)
    summary = pd.read_csv(OUT / "value.csv").set_index(["variant", "seed"])
    minimum = np.inf
    max_excess = -np.inf
    repeat = {}
    for variant in ["raw", "yaw_only"]:
        values = []
        for j, s in enumerate(SEEDS):
            ps = endpoints(s)
            models = np.stack([n, ps])
            if variant == "yaw_only":
                ref = (n + np.mean([endpoints(k) for k in SEEDS if k != s], axis=0)) / 2
                d = models[:, :, 1, 0] - models[:, :, 0, 0]
                mid = ref[:, :, 0].mean(1)
                models[:, :, 0, 0] = mid - d / 2
                models[:, :, 1, 0] = mid + d / 2
                models[:, :, :, 1] = ref[:, :, 1]
                penalty = 0.25 * (abs(ref[:, 1, 1]) - abs(ref[:, 0, 1]))
                minimum = min(minimum, (d - abs(penalty)).min())

            # Opposing preferences produce the smaller of two absolute advantages.
            def loss(i):
                return (
                    abs(models[:, :, i, 0, None] - target)
                    + abs(models[:, :, i, 1, None]) / 4
                )

            u, v = loss(0) - loss(1)
            R = np.where(u * v < 0, np.minimum(abs(u), abs(v)), 0)
            close(R, saved[variant][j])
            if variant == "yaw_only":
                excess = R - abs(d[0] - d[1])[:, None] / 2
                max_excess = max(max_excess, excess.max())
                assert max_excess <= 1e-9
            values.append(R)
        counts = []
        for k, s in enumerate([*SEEDS, 0]):
            arr = np.array(values if not s else [values[k]])
            rec = summary.loc[variant, s]
            weights = np.array([1 / sum(sub.day == d) for d in sub.day])
            dates = [d for d in DAYS if (arr[:, sub.day == d] > 1).any()]
            assert rec.days == (
                " ".join(map(str, dates)) or "none"
            ) and rec.n_days == len(dates)
            mean = lambda a: np.average(a.mean((0, 2)), weights=weights)
            close(
                [rec["mean"], rec.fraction, rec.maximum],
                [mean(arr), mean(arr > 1), arr.max()],
            )
            if s:
                counts.append(len(dates))
        repeat[variant] = sum(count >= 2 for count in counts) >= 2
    return dict(
        repeated=repeat,
        margin_min_deg=float(minimum),
        bound_max_excess_deg=float(max_excess),
        cells_per_variant=int(np.prod(saved["raw"].shape)),
    )


if __name__ == "__main__":
    _, t, x, paths = frozen()
    blocks = pd.read_pickle(LOCAL / "blocks.pkl")
    result = verify_trials(x, t, paths, blocks)
    result.update(verify_value(x, paths))
    decision = json.loads((OUT / "decision.json").read_text())
    close(result["delta_pp"], decision["delta_pp"])
    for k in ["absolute", "relative", "repeated"]:
        assert result[k] == decision[k]
    rep = result["repeated"]
    if not rep["yaw_only"]:
        assert decision["route"] == (
            "robust_offset_roll" if rep["raw"] else "multistage"
        )
    result.update(
        old_W=old_rates(x.loc[ids(pd.read_pickle(OLD / "blocks.pkl"))], t, paths),
        disjoint_flights=True,
        pure_invariant=True,
        block_diagonal_Q_equals_H=True,
        float64=1e-9,
        inference=1e-5,
    )
    print(result)
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
