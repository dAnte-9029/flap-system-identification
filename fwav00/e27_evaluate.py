"""Evaluation after policy lock. Prefix choice precedes observation and settlement."""
import json
import numpy as np
import pandas as pd
from e25_design import frozen, SEEDS, MODELS, valid, close, plans
from e27_solve import (
    LOCAL,
    OUT,
    E25,
    EPS,
    LEAVES,
    T,
    NAMES,
    DAYS,
    TABLE,
    PREFIX,
    directed,
    observe,
    cost,
    load,
    L,
)


def inputs():
    with np.load(LOCAL / "locked.npz") as f:
        origins, idx, trees, seen = [f[k] for k in ("origin", "idx", "trees", "seen")]
    _, t, x, paths = frozen()
    sub = x[x.S & (x["mode"] == 3)]
    np.testing.assert_array_equal(origins, sub.index)
    np.testing.assert_array_equal(idx, sub.idx)
    extra = pd.read_pickle(E25 / "L.pkl")
    assert len(extra) == 588 and not extra.duplicated(["origin", "kind", "seed"]).any()
    paths.update({(r.origin, r.kind, r.seed): r for r in extra.itertuples()})
    candidates = []
    facts = []
    for d in DAYS:
        lo, hi = load(f"fit{d}")["bounds"]
        for i, row in sub[sub.day == d].iterrows():
            prefix = t[row.idx, :6]
            a, b = plans(prefix)
            h = np.tile(prefix[5, 5:], (10, 1))
            l = h.copy()
            l[:, 0] *= L
            np.testing.assert_array_equal(a[:3], l[:3])
            np.testing.assert_array_equal(b[:3], h[:3])
            for m, s in MODELS:
                for k in LEAVES:
                    r = paths[i, m + k, s]
                    assert (
                        not r.fail
                        and not r.outside
                        and r.hits.shape == (10,)
                        and r.hits.all()
                    )
                    assert (
                        all(map(valid, r.path))
                        and (r.path[:, :4] >= lo).all()
                        and (r.path[:, :4] <= hi).all()
                    )
                assert not paths[i, m + "F", s].fail
    for m, s in MODELS:

        def read(k):
            return np.stack(
                [
                    directed(paths[i, m + k, s].path, sub.at[i, "sign"])
                    for i in sub.index
                ]
            )

        z = np.stack([read(k) for k in LEAVES], 1)
        close(z[:, ::2, :3], z[:, 1::2, :3], 1e-5)
        candidates.append(z)
        facts.append(read("F"))
    z, f = np.stack(candidates), np.stack(facts)
    y = directed(t[idx, 6:, :5], sub.sign.to_numpy()[:, None, None])
    assert np.isfinite([*f, y]).all()
    return sub, trees, seen, z, f, y


def act(trees, visible, n_prediction):
    # Gather only the committed prefix. No outcome or model identifier is passed.
    p = PREFIX[trees]
    i = np.arange(len(p))[:, None, None]
    h = observe(visible[i, p], n_prediction[i, p])
    return h, TABLE[trees, h]


def evaluate(sub, trees, seen, z, f, y):
    prefix = PREFIX[trees]
    hs, actions, losses, unseen = [], [], [], []
    i = np.arange(len(sub))[:, None, None]
    for base, factual in zip(z, f):
        visible = base[:, ::2, 1] + (y[:, 1] - factual[:, 1])[:, None]
        h, leaf = act(trees, visible, z[0, :, ::2, 1])
        hs.append(h)
        actions.append(leaf)
        unseen.append(~seen[i, prefix, h])
        offset = y - factual
        shifted = base + offset[:, None]
        close(factual + offset, y)
        for j in range(4):
            close(shifted - shifted[:, j : j + 1], base - base[:, j : j + 1])
        losses.append(cost(shifted[:, :, 9]))
    hs, actions, losses, unseen = map(np.stack, [hs, actions, losses, unseen])
    raw = np.take_along_axis(losses, actions, axis=2)
    r = raw - losses.min(2, keepdims=True)
    assert np.isfinite(r).all() and (r >= 0).all()
    np.savez(
        LOCAL / "evaluation.npz",
        h=hs,
        actions=actions,
        losses=losses,
        r=r,
        unseen=unseen,
    )
    return hs, actions, losses, unseen, raw, r


def mix(sub, trees, hs, losses):
    # Each recipient gets each donor's h with probability 1/group size.
    mixed = np.zeros_like(hs[1:, :, 3], float)
    single = np.zeros_like(mixed, bool)
    groups = singletons = 0
    for d in DAYS:
        idx = np.flatnonzero(sub.day == d)
        codes = trees[idx, 3]
        regrets = losses[1:, idx] - losses[1:, idx].min(2, keepdims=True)
        for p in (0, 1):
            mask = PREFIX[codes] == p
            size = mask.sum(0)
            groups += 3 * sum(size > 0)
            singletons += 3 * sum(size == 1)
            single[:, idx] |= mask & (size == 1)
            for k in range(4):
                freq = ((hs[1:, idx, 3] == k) & mask).sum(1) / np.maximum(size, 1)
                chosen = TABLE[codes, k]
                v = np.take_along_axis(regrets, chosen[None, :, None, :], axis=2)[
                    :, :, 0
                ]
                mixed[:, idx] += v * mask * freq[:, None]
    np.savez(LOCAL / "mix.npz", mixed=mixed, single=single)
    return mixed, single, groups, singletons


def daily(sub, v):
    # seed x start x target
    return np.stack([v[:, sub.day == d].mean(axis=(1, 2)) for d in DAYS])


def summarize(sub, trees, hs, actions, losses, unseen, raw, r):
    mixed, single, groups, singletons = mix(sub, trees, hs, losses)
    summaries = []
    details = []
    pref = PREFIX[trees]
    for label, sl in [("P", slice(1, None)), ("N", slice(0, 1))]:
        for j, key in enumerate(NAMES):
            values = dict(
                J=r[sl, :, j],
                cost=raw[sl, :, j],
                above=r[sl, :, j] > 1,
                unseen=unseen[sl, :, j],
                early=(pref[:, j] == 0)[None],
                hold=(pref[:, j] == 1)[None],
                leaf_change=actions[sl, :, j] != actions[sl, :, 2],
                prefix_change=(pref[:, j] != pref[:, 2])[None],
            )
            m = {k: daily(sub, v).mean(1) for k, v in values.items()}
            summaries.append(
                dict(
                    model=label,
                    policy=key,
                    cells=values["J"].size,
                    **{k: v.mean() for k, v in m.items()},
                    worst=m["J"].max(),
                    worst_day=DAYS[np.argmax(m["J"])],
                )
            )
            for u, d in enumerate(DAYS):
                details.append(
                    dict(
                        model=label,
                        policy=key,
                        day=d,
                        **{k: v[u] for k, v in m.items()},
                    )
                )
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "policies.csv", index=False)
    pd.DataFrame(details).to_csv(OUT / "daily.csv", index=False)
    J = summary[summary.model == "P"].set_index("policy")
    old, new = [daily(sub, r[1:, :, j]) for j in (2, 3)]
    shuffled = daily(sub, mixed)
    delta = old - new
    day = delta.mean(1)
    seed = delta.mean(0)
    gain = day.mean()
    info = (shuffled - new).mean()
    best = np.flatnonzero(day >= day.max() - EPS)[0]
    rest = np.delete(day, best).mean()
    no11 = np.delete(day, DAYS.index(11)).mean()
    close(gain, (old - shuffled).mean() + info)
    stats = []
    for label, keys, axis in [("day", DAYS, 1), ("seed", SEEDS, 0)]:
        for j, k in enumerate(keys):
            stats.append(
                dict(
                    by=label,
                    key=k,
                    R0=old.mean(axis)[j],
                    R1=new.mean(axis)[j],
                    mix=shuffled.mean(axis)[j],
                    delta=delta.mean(axis)[j],
                    I=(shuffled - new).mean(axis)[j],
                    singleton=daily(sub, single).mean(axis)[j],
                )
            )
    pd.DataFrame(stats).to_csv(OUT / "contrasts.csv", index=False)
    base = J.loc["R0", "J"]
    robust_drop = J.loc["E1", "worst"] - J.loc["R1", "worst"]
    excess = J.loc["R1", "J"] - J.loc["E1", "J"]
    robust = bool(robust_drop >= 0.10 and excess <= 0.02)
    gates = dict(
        size=bool(base > 0 and gain >= 0.1 and gain >= 0.1 * base),
        stable=bool(sum(day > EPS) >= 5 and sum(seed > EPS) >= 2 and rest > EPS),
        paired=bool(info >= gain / 2),
        baseline=bool(J.loc["R1", "J"] <= min(J.loc["E0", "J"], J.loc["N", "J"]) + EPS),
    )
    passed = all(gates.values())
    result = dict(
        delta=gain,
        relative=gain / base if base else None,
        positive_days=int(sum(day > EPS)),
        positive_seeds=int(sum(seed > EPS)),
        best_day=DAYS[best],
        without_best=rest,
        without11=no11,
        J_mix=shuffled.mean(),
        I=info,
        other=(old - shuffled).mean(),
        singleton_weighted=daily(sub, single).mean(),
        singleton_cells=int(single.sum()),
        groups=int(groups),
        singleton_groups=int(singletons),
        worst_drop=robust_drop,
        mean_excess=excess,
        robust=robust,
        E_gain=J.loc["E0", "J"] - J.loc["E1", "J"],
        gates=gates,
        passed=passed,
    )
    if passed:
        result.update(route="longer_robust" if robust else "longer_mean")
    else:
        prefix_min = losses[1:].reshape(3, len(sub), 2, 2, len(T)).min(3)
        chosen = np.take_along_axis(prefix_min, pref[None, :, 3:4], axis=2)[:, :, 0]
        first = chosen - losses[1:].min(2)
        later = raw[1:, :, 3] - chosen
        close(first + later, r[1:, :, 3])
        f, l = [daily(sub, v).mean() for v in (first, later)]
        close(f + l, J.loc["R1", "J"])
        result.update(
            prefix_loss=f,
            continuation_loss=l,
            prefix_share=f / (f + l) if f + l else None,
            route="conflict"
            if f + l < 0.10
            else "later_commitment"
            if f >= l
            else "remaining_turn",
        )
    (OUT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    sub, trees, seen, z, f, y = inputs()
    summarize(sub, trees, *evaluate(sub, trees, seen, z, f, y))
    config = dict(
        plan="c51d1f6",
        baseline="d22c580",
        model="N",
        evaluation=SEEDS,
        days=DAYS,
        leaves=LEAVES,
        grid_s=0.2,
        observe_s=0.4,
        commit_s=0.6,
        targets=[0, 30, 0.25],
        roll_cost=0.25,
        tie=EPS,
        trees=32,
        policies=NAMES,
        min_gain=0.1,
        min_relative=0.1,
        min_days=5,
        min_seeds=2,
        min_information_fraction=0.5,
        worst_drop=0.10,
        max_excess=0.02,
    )
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
