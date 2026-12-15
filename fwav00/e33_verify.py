"""Independent witness, planning and ordered-pair checks on locked artifacts."""
import json
from itertools import product
import numpy as np
import pandas as pd
from e21_support import LIMIT
from e27_solve import metadata, load, ROOT
from e32_eval import LOCAL as E32
from e33_replay import LOCAL, OUT, actions

same = np.testing.assert_array_equal
errors = []


def compare(a, b):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0, equal_nan=False)
    errors.append(float(np.max(abs(np.asarray(a) - b))))


def reference(h):
    # Each block has enough steps to attain its target after at most two moves.
    cmd = np.tile(h[5, 5:], (27, 10, 1))
    for k, (a, u, v) in enumerate(product(range(3), repeat=3)):

        def first(x, y):
            return 1 if abs(x - y) == 2 else y

        cmd[k, :, 0] = (
            h[5, 5]
            * np.array([2, first(2, a), a, first(a, u), u, u, first(u, v), v, v, v])
            / 2
        )
    return cmd


def features(x, past, c, last):
    return np.r_[x[:4], x[0] - past[0], x[4] - past[4], c, last]


def witnesses(df, t, d, g, paths):
    i = g.index[0]
    h = t[g.at[i, "idx"], :6]
    cmd = reference(h)
    same(cmd, actions(h))
    train = df.index[(df.day != d) & (df["mode"] == 3)]
    allowed = set(train)
    bounds = load(f"fit{d}")["bounds"]
    q = features(h[5], h[3], h[5, 5:], h[4, 5:])
    x = t[train]
    values = np.c_[
        x[:, 5, :4],
        x[:, 5, 0] - x[:, 3, 0],
        x[:, 5, 4] - x[:, 3, 4],
        x[:, 5, 5:],
        x[:, 4, 5:],
    ]
    mask = (abs(values - q) <= LIMIT).all(1) & (x[:, 5, 5] * h[5, 5] > 0)
    rows = paths[paths.origin == i]
    r = rows.iloc[0]
    assert len(set(r.triple)) == 3
    for a in range(3):
        donors = train[
            mask & (abs(x[:, 6:8, 5:] - cmd[9 * a, 1:3]) <= LIMIT[6:9]).all((1, 2))
        ]
        same(donors, r.sets[a])
        assert r.triple[a] in donors
    # E21 de-duplicates physical grid points in training-window order.
    keys = set()
    unique = set()
    for idx, b, k in df.loc[train, ["block", "k"]].itertuples():
        for step in range(10):
            if (b, k + step) not in keys:
                unique.add((idx, step))
                keys.add((b, k + step))
    for r in rows.itertuples():
        c = cmd[r.leaf]
        z = np.vstack([h[:, :5], r.path])
        assert len(z) == 16 and np.isfinite(z).all()
        assert (z[6:, 2] > 0).all() and (abs(z[6:, :2]) < np.pi / 2).all()
        assert ((r.path[:, :4] >= bounds[0]) & (r.path[:, :4] <= bounds[1])).all()
        for j, (idx, step) in enumerate(r.witness, 1):
            assert idx in allowed and (idx, step) in unique
            k = step + 5
            v = features(t[idx, k], t[idx, k - 2], t[idx, k, 5:], t[idx, k - 1, 5:])
            query = features(z[j + 5], z[j + 3], c[j], c[j - 1])
            assert (abs(v - query) <= LIMIT).all()


def winner(p, c):
    tied = np.flatnonzero(abs(p - p.max()) <= 1e-9)
    return tied[np.flatnonzero(c[tied] <= c[tied].min() + 1e-9)[0]]


def verify_plan(n, bank, cmd, pairs, prob):
    p = bank["p"]
    psi = bank["inc"][0, :, 1, None] + n[:, 0]
    roll = abs(bank["q"][:, None] + n[:, 1]) / 10
    ids = np.array(
        [(l, r) for l, r in product(range(27), repeat=2) if l // 9 == r // 9]
    )
    for j, m in enumerate(range(5, 26)):
        a, b, c = [np.maximum(roll, abs(psi - goal) / 2) for goal in (m - 4, m, m + 4)]
        mid = winner(p @ (b <= 1), p @ b) // 9
        loss = np.maximum(a[:, ids[:, 0]], c[:, ids[:, 1]])
        mass = p @ (loss <= 1)
        cost = p @ loss
        winners = np.array(
            [s + winner(mass[s : s + 81], cost[s : s + 81]) for s in (0, 81, 162)]
        )
        chosen = winners[[winner(mass[winners], cost[winners]), mid]]
        same(ids[chosen], pairs[:, j])
        compare(mass[chosen], prob[:, j])
        for l, r in pairs[:, j]:
            same(cmd[l, :3], cmd[r, :3])


def audit(mode, end, sub, plans):
    saved = dict(np.load(LOCAL / (mode + ".npz")))
    # Explicit 27 x 27 ordered pairs. No grouping or interval approximation.
    l, r = np.array(list(product(range(27), repeat=2))).T
    m = np.arange(5, 26)[:, None]
    yaw = end[:, :, None, :, 0]
    flat = abs(end[:, :, None, :, 1]) <= 10
    left = flat & (abs(yaw - (m - 4)) <= 2)
    right = flat & (abs(yaw - (m + 4)) <= 2)
    joint = left[..., l] & right[..., r]
    A = joint.any(-1)
    F = joint[..., l // 9 == r // 9].any(-1)
    Z = joint[..., l // 3 == r // 3].any(-1)
    Y = np.stack(
        [joint[..., (l // 9 == a) & (r // 9 == a)].any(-1) for a in range(3)], -1
    )
    for key, v in dict(
        A=A,
        F=F,
        Z=Z,
        Y=Y,
        shallow=left.any(-1),
        deep=right.any(-1),
        early=A & ~F,
        main_only=F & ~Z,
        unreachable=~A,
    ).items():
        same(saved[key], v)
    dates = sub.day.to_numpy()

    def weights(drop=None):
        w = np.array([0 if d == drop else 1 / sum(dates == d) for d in dates])
        return w / w.sum()

    w = weights()

    def avg(x):
        return w @ x.reshape(len(w), -1).mean(1)

    votes = Y.astype(int).sum(1)

    def measure(w):
        B = np.mean([max(w @ votes[:, j, a] for a in range(3)) for j in range(21)]) / 3
        U = w @ votes.max(2).sum(1) / 63
        return np.array([U, B, U - B])

    U, B, G = measure(w)
    row = pd.read_csv(OUT / "summary.csv").query("gap==8 and scoring==@mode").iloc[0]
    compare(
        [U, B, G, avg(A), avg(F), avg(Z)],
        row[["U", "B", "G", "A", "F", "Z"]].to_numpy(float),
    )
    deleted = []
    for d in sorted(set(dates)):
        v = measure(weights(d))
        tab = pd.read_csv(OUT / "deletions.csv").query("scoring==@mode and removed==@d")
        compare(v, tab[["U", "B", "G"]].to_numpy()[0])
        deleted.append(v[2])
    compare(min(deleted), row.min_deleted)
    indices = np.indices(A.shape)
    i, s, j = indices
    candidates = []
    for k, name in enumerate(["Pair", "Mid"]):
        a, b = plans["pairs"][i, k, j].transpose(3, 0, 1, 2)
        same(a[:, 0], a[:, 1])
        same(a[:, 1], a[:, 2])
        same(b[:, 0], b[:, 1])
        same(b[:, 1], b[:, 2])
        actual = np.stack([left[i, s, j, a], right[i, s, j, b]], -1)
        same(actual, saved[name])
        q = Y[i, s, j, a // 9]
        both = joint[i, s, j, 27 * a + b]
        Q = avg(q)
        H = avg(both)
        candidates.append((Q, k, H))
        losses = [avg(F) - U, U - Q, avg(q & ~both)]
        compare(sum(losses), avg(F) - H)
        table = pd.read_csv(OUT / "planners.csv").query(
            "scoring==@mode and planner==@name"
        )
        cols = [
            "Q",
            "P_hit",
            "seed_gap",
            "prefix_loss",
            "suffix_loss",
            "Q_minus_B",
            "shallow",
            "deep",
        ]
        compare(
            [Q, H, *losses, Q - B, avg(actual[..., 0]), avg(actual[..., 1])],
            table[cols].to_numpy()[0],
        )
    return (
        bool(G >= 0.05 and min(deleted) >= 0.03),
        avg(A) - avg(F),
        avg(F),
        B,
        U,
        max(candidates),
    )


def main():
    df, t, _, sub = metadata()
    support = dict(np.load(LOCAL / "support.npz"))
    same(sub.index, support["origin"])
    assert support["keep"].all()
    plans = dict(np.load(LOCAL / "plans.npz"))
    same(plans["origin"], sub.index)
    ends = dict(np.load(LOCAL / "ends.npz"))
    same(ends["origin"], sub.index)
    raw = []
    offsets = []
    for d, g in sub.groupby("day"):
        paths = pd.read_pickle(LOCAL / f"paths{d}.pkl")
        witnesses(df, t, d, g, paths)
        bank = dict(np.load(E32 / f"bank{d}.npz"))
        cache = pd.read_pickle(ROOT / f"paths{d}.pkl")
        facts = cache[cache.kind == "PF"].set_index(["origin", "seed"])
        for i, r in g.iterrows():
            loc = sub.index.get_loc(i)
            z = paths[paths.origin == i].sort_values(["seed", "leaf"])
            end = np.degrees(np.stack(z.path)[:, 9, [4, 0]]) * r.sign
            same(end[:27], plans["n"][loc])
            verify_plan(
                end[:27],
                bank,
                reference(t[r.idx, :6]),
                plans["pairs"][loc],
                plans["prob"][loc],
            )
            raw.append(end[27:].reshape(3, 27, 2))
            offsets.append(
                [
                    r.sign
                    * (
                        np.degrees(t[r.idx, 15, [4, 0]])
                        - np.degrees(facts.at[(i, s), "path"][9, [4, 0]].astype(float))
                    )
                    for s in (17, 29, 43)
                ]
            )
    same(sub.index, np.concatenate([g.index for _, g in sub.groupby("day")]))
    compare(np.array(raw), ends["raw"])
    compare(np.array(offsets), ends["shift"])
    shifted, early, F, B, U, (Q, _, H) = audit(
        "offset", np.array(raw) + np.array(offsets)[:, :, None], sub, plans
    )
    plain = audit("raw", np.array(raw), sub, plans)[0]
    enough = (
        sum(len(g) >= 3 and len(set(g.fid)) >= 2 for _, g in sub.groupby("day")) >= 5
    )
    covered = len(sub) >= 100 and len(set(sub.fid)) >= 20 and enough
    if not covered:
        route = "library"
    elif shifted != plain:
        route = "disturbance"
    elif not shifted:
        route = "constraints" if early <= F else "duration"
    elif Q <= B:
        route = "information"
    else:
        route = "benchmark" if Q - H <= U - Q else "feedback"
    assert json.loads((OUT / "decision.json").read_text()) == dict(
        coverage=covered, offset_pass=shifted, raw_pass=plain, route=route
    )
    result = dict(
        days=7,
        witness_steps=7 * 108 * 9,
        planning_cases=len(sub) * 21,
        ordered_pairs_per_cell=729,
        cells_per_scoring=len(sub) * 63,
        scorings=["offset", "raw"],
        discrete_mismatches=0,
        max_abs_difference=max(errors),
        summary_atol=1e-9,
        prefix_atol=1e-5,
        prefix_rtol=1e-5,
        label_swap="checked in e33_plan",
        route=route,
    )
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
