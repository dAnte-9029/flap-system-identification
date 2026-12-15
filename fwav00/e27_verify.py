"""Independent direct enumeration, path-based settlement and donor-by-donor mixing."""
import json
from itertools import product
import numpy as np
import pandas as pd
from e27_solve import LOCAL, OUT, E25, ROOT, DAYS, load, solve
from e27_evaluate import act
from e25_design import close

ARMS = "ALBH"
SEEDS = [0, 17, 29, 43]
GOALS = np.linspace(0, 30, 121)
TREES = list(product([0, 1], repeat=5))
EPS = 1e-9


def symbol(v):
    psi, phi = np.where(abs(v) <= EPS, 0, v).T
    return 2 * (psi >= 0) + (phi >= 0)


def direct(base, errors, dates):
    # Explicitly execute all 32 trees in each individual donor scenario.
    z = base[None] + errors[:, None]
    loss = np.abs(z[:, :, 9, 0, None] - GOALS) + np.abs(z[:, :, 9, 1, None]) / 4
    oracle = loss.min(1)
    daily = []
    for prefix, *bits in TREES:
        h = symbol(z[:, 2 * prefix, 1] - base[2 * prefix, 1])
        leaf = 2 * prefix + np.array(bits)[h]
        r = loss[np.arange(len(h)), leaf] - oracle
        daily.append([r[dates == d].mean(0) for d in sorted(set(dates))])
    v = np.array(daily)
    mean, worst = v.mean(1), v.max(1)
    constants = [0, 15, 16, 31]

    def best(u, v, options):
        candidates = [k for k in options if u[k] <= min(u[i] for i in options) + EPS]
        low = min(v[k] for k in candidates)
        return min(
            (k for k in candidates if v[k] <= low + EPS),
            key=lambda k: (k not in constants, TREES[k]),
        )

    # All four symbols occur in every actual fold.
    for prefix in (0, 1):
        assert set(symbol(z[:, 2 * prefix, 1] - base[2 * prefix, 1])) == set(range(4))
    out = []
    for u, w in [(mean, worst), (worst, mean)]:
        for opts in [constants, range(32)]:
            out.append([best(a, b, opts) for a, b in zip(u.T, w.T)])
    costs = abs(base[:, 9, 0, None] - GOALS) + abs(base[:, 9, 1, None]) / 4
    out.append(
        [
            constants[next(i for i, l in enumerate(a) if l <= min(a) + EPS)]
            for a in costs.T
        ]
    )
    return np.array(out)


def check_solver(x, sub, t, trees, base):
    for d in DAYS:
        rows = x[(x["mode"] == 3) & (x.day != d)]
        with np.load(LOCAL / f"cal{d}.npz") as data:
            np.testing.assert_array_equal(data["origin"], rows.index)
            np.testing.assert_array_equal(data["idx"], rows.idx)
            assert set(rows.idx) <= set(load(f"fit{d}")["train"])
            err = (
                np.degrees((t[rows.idx, 6:, :5] - data["paths"])[:, :, [4, 0]])
                * rows.sign.values[:, None, None]
            )
        first = sub.index.get_loc(sub.index[sub.day == d].min())
        np.testing.assert_array_equal(
            direct(base[first], err, rows.day.to_numpy()), trees[first]
        )
        for i in np.flatnonzero(sub.day == d):
            np.testing.assert_array_equal(
                solve(base[i], err, rows.day.to_numpy())[0], trees[i]
            )


def main():
    df, t, ev = load("data")
    x = pd.read_pickle(ROOT / "events.pkl")
    sub = x[x.S & (x["mode"] == 3)]
    np.testing.assert_array_equal(sub.idx, ev.loc[sub.index, "idx"])
    with np.load(LOCAL / "locked.npz") as data:
        np.testing.assert_array_equal(data["origin"], sub.index)
        trees = data["trees"]
        assert data["seen"].all()
    cache = {}
    for path in [ROOT / f"paths{d}.pkl" for d in DAYS] + [E25 / "L.pkl"]:
        for r in pd.read_pickle(path).itertuples():
            if r.origin in sub.index and r.kind[0] in "NP" and r.kind[1] in "ALBHF":
                assert (r.kind[0] == "N") == (r.seed == 0)
                key = (r.origin, r.seed, r.kind[1])
                assert key not in cache
                cache[key] = r.path

    def read(i, s, k):
        return np.rad2deg(cache[i, s, k][:, [4, 0]].astype(float)) * x.at[i, "sign"]

    base = np.array([[read(i, 0, k) for k in ARMS] for i in sub.index])
    # Poison all evaluation labels and P paths. The design consumes N and non-held rows only.
    for d in DAYS:
        altered = t.copy()
        altered[df.index[df.day == d], 6:, :5] = np.nan
        selected = sub[sub.day == d]
        for i in selected.index:
            for s in SEEDS[1:]:
                for k in "ALBHF":
                    cache[i, s, k] = np.full((10, 5), np.nan)
        with np.load(LOCAL / f"cal{d}.npz") as cal:
            err = (
                np.degrees((altered[cal["idx"], 6:, :5] - cal["paths"])[:, :, [4, 0]])
                * x.loc[cal["origin"], "sign"].values[:, None, None]
            )
            days = x.loc[cal["origin"], "day"].values
        for i in selected.index:
            j = sub.index.get_loc(i)
            n = np.stack([read(i, 0, k) for k in ARMS])
            np.testing.assert_array_equal(solve(n, err, days)[0], trees[j])
    check_solver(x, sub, t, trees, base)
    # Reload scoring data only after the intervention on the solver inputs.
    for path in [ROOT / f"paths{d}.pkl" for d in DAYS] + [E25 / "L.pkl"]:
        for r in pd.read_pickle(path).itertuples():
            if r.kind[0] == "P" and r.origin in sub.index and r.kind[1] in "ALBHF":
                cache[r.origin, r.seed, r.kind[1]] = r.path
    locked = np.load(LOCAL / "evaluation.npz")
    prefix = trees // 16
    lookup = np.array([[2 * p + j for j in bits] for p, *bits in TREES])
    r_all = []
    mix = []
    solo = []
    losses = []
    for j, s in enumerate(SEEDS):
        simulated = []
        for i in sub.index:
            y = np.rad2deg(t[x.at[i, "idx"], 6:, :5][:, [4, 0]]) * x.at[i, "sign"]
            factual = read(i, s, "F")
            leaves = np.stack([read(i, s, k) for k in ARMS])
            outcomes = y + (leaves - factual)
            close(leaves[:, :3][::2], leaves[:, :3][1::2], 1e-5)
            close(
                outcomes[:, None] - outcomes[None, :], leaves[:, None] - leaves[None, :]
            )
            close(factual + (y - factual), y)
            simulated.append(outcomes)
        z = np.stack(simulated)
        categories = symbol((z[:, ::2, 1] - base[:, ::2, 1]).reshape(-1, 2)).reshape(
            -1, 2
        )
        h = categories[np.arange(len(sub))[:, None, None], prefix]
        leaf = lookup[trees, h]
        np.testing.assert_array_equal(h, locked["h"][j])
        np.testing.assert_array_equal(leaf, locked["actions"][j])
        corrupted = z.copy()
        corrupted[:, :, 2:] = np.nan
        for p in [0, 1]:
            visible = corrupted[:, ::2, 1].copy()
            visible[:, 1 - p] = np.nan
            hh, ll = act(trees, visible, base[:, ::2, 1])
            np.testing.assert_array_equal(hh[prefix == p], h[prefix == p])
            np.testing.assert_array_equal(ll[prefix == p], leaf[prefix == p])
        cost = np.abs(z[:, :, 9, 0, None] - GOALS) + np.abs(z[:, :, 9, 1, None]) / 4
        close(cost, locked["losses"][j])
        excess = cost - cost.min(axis=1, keepdims=True)
        regret = excess[np.arange(len(sub))[:, None, None], leaf, np.arange(121)]
        close(regret, locked["r"][j])
        r_all.append(regret)
        losses.append(cost)
        if not s:
            continue
        shuffled = np.zeros((len(sub), 121))
        single = np.zeros_like(shuffled, bool)
        for d in DAYS:
            daily = np.flatnonzero(sub.day == d)
            for target in range(121):
                for p in (0, 1):
                    group = daily[prefix[daily, 3, target] == p]
                    if len(group) == 0:
                        continue
                    # Cartesian product of recipients and observed peer symbols.
                    chosen = lookup[
                        trees[group, 3, target, None], h[group, 3, target][None, :]
                    ]
                    shuffled[group, target] = excess[
                        group[:, None], chosen, target
                    ].mean(1)
                    single[group, target] = len(group) == 1
        mix.append(shuffled)
        solo.append(single)
    with np.load(LOCAL / "mix.npz") as ref:
        close(mix, ref["mixed"])
        np.testing.assert_array_equal(solo, ref["single"])
    r = np.array(r_all)

    def daily(v):
        return np.array([np.mean(v[:, sub.day == d]) for d in DAYS])

    def mean(v):
        return daily(v).mean()

    a, b = [r[1:, :, k] for k in [2, 3]]
    mix = np.array(mix)
    delta = mean(a - b)
    I = mean(mix - b)
    summary = pd.read_csv(OUT / "policies.csv").set_index(["model", "policy"])
    for label, sl in [("N", slice(0, 1)), ("P", slice(1, None))]:
        for k, key in enumerate(["E0", "E1", "R0", "R1", "N"]):
            rec = summary.loc[label, key]
            v = r[sl, :, k]
            raw = v + np.array(losses)[sl].min(2)
            close(
                [mean(v), mean(raw), mean(v > 1), daily(v).max()],
                [rec.J, rec.cost, rec.above, rec.worst],
            )
    dec = json.loads((OUT / "decision.json").read_text())
    close(
        [delta, I, mean(mix), mean(a - mix)],
        [dec[k] for k in ["delta", "I", "J_mix", "other"]],
    )
    contrasts = pd.read_csv(OUT / "contrasts.csv")
    close(daily(a - b), contrasts.delta[:7])
    close([mean((a - b)[j : j + 1]) for j in range(3)], contrasts.delta[7:])
    robust = daily(r[1:, :, 1]).max() - daily(b).max()
    close(robust, dec["worst_drop"])
    gains = daily(a - b)
    best = np.flatnonzero(gains >= max(gains) - EPS)[0]
    remainder = np.delete(gains, best).mean()
    seed_gains = [mean((a - b)[j : j + 1]) for j in range(3)]
    close(
        [remainder, np.delete(gains, DAYS.index(11)).mean(), mean(b - r[1:, :, 1])],
        [dec["without_best"], dec["without11"], dec["mean_excess"]],
    )
    assert dec["robust"] == (robust >= 0.10 and mean(b - r[1:, :, 1]) <= 0.02)
    passed = (
        mean(a) > 0
        and delta >= max(0.10, 0.10 * mean(a))
        and sum(gains > EPS) >= 5
        and sum(v > EPS for v in seed_gains) >= 2
        and remainder > EPS
        and 2 * I >= delta
        and mean(b) <= min(mean(r[1:, :, 0]), mean(r[1:, :, 4])) + EPS
    )
    assert passed == dec["passed"]
    if not dec["passed"]:
        c = np.array(losses)[1:]
        first = np.where(
            prefix[None, :, 3] == 0,
            np.minimum(c[:, :, 0], c[:, :, 1]),
            np.minimum(c[:, :, 2], c[:, :, 3]),
        ) - c.min(2)
        close(
            [mean(first), mean(b - first)],
            [dec["prefix_loss"], dec["continuation_loss"]],
        )
        assert dec["route"] == (
            "conflict"
            if mean(b) < 0.1
            else "later_commitment"
            if 2 * mean(first) >= mean(b)
            else "remaining_turn"
        )
    result = dict(
        direct_origins=7,
        direct_targets=7 * 121,
        candidates=32,
        policies=5,
        starts=len(sub),
        P_cells_per_policy=a.size,
        N_cells_per_policy=int(r[0, :, 0].size),
        delta=delta,
        I=I,
        J_mix=mean(mix),
        worst_drop=robust,
        checks=[
            "isolation",
            "prefix",
            "nonanticipation",
            "factual_identity",
            "action_contrasts",
            "optimal_trees",
            "training_dominance",
            "all_choices",
            "peer_exchange",
            "decomposition",
        ],
        float64=1e-9,
        inference=1e-5,
    )
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
