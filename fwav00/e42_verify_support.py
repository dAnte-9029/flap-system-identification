"""Rebuild integer commands, check exact segment witnesses and step calipers."""
import numpy as np
from e21_support import LIMIT, U
from e42_replay import (
    DAYS,
    load,
    get,
    same,
    library,
    commands,
    SPEC,
    cohort,
    LOCAL,
    store,
)


def integer_library():
    base = []
    corrected = []
    spec = []
    for l in range(36):
        a = l // 12
        q = 1 + l // 6 % 2
        r = 5 + l % 6
        # Piecewise closed form, independent of the command recurrence.
        prefix = [2, max(1, a), a, a + np.sign(q - a)]
        original = prefix + [q] * (r - 4) + [q - 1] + [0] * (14 - r)
        base.append(original)
        for k in range(15):
            if k - (r + q - 1) < 2 or k + q >= 15:
                continue
            for direction in (1, -1):
                levels = original.copy()
                levels[k : k + q] = [direction] * q
                corrected.append(levels)
                spec.append([l, a, q, r, k, direction])
    table = np.array(base)
    rows = []
    for key, levels in zip(spec, corrected):
        l, a, q, r, k, s = key
        options = np.arange(l // 6 * 6, l // 6 * 6 + 6)
        eq = options[table[options].sum(1) == sum(levels)]
        assert len(eq) == int(5 <= r + s <= 10)
        assert sum(levels) - sum(base[l]) == s * q
        rows.append(key + [eq.item() if len(eq) else -1])
    levels = np.array(base + corrected)
    assert len(np.unique(levels, axis=0)) == 288 and not levels[:, -1].any()
    assert (abs(np.diff(levels, axis=1)) <= 1).all()
    same(rows, SPEC)
    assert sum(v[-1] < 0 for v in rows) == 42
    assert not any(v[2] == 2 and v[3] == 10 for v in rows)
    assert max(v[4] for v in rows) == 13
    assert all(v[2] == 1 for v in rows if v[4] == 13)
    assert min(v[4] for v in rows if v[2:4] == [2, 6]) == 9
    return levels


def rebuild(h, levels):
    u = np.tile(h[5, 5:], (288, 15, 1))
    u[..., 0] *= levels / 2
    same(u[:36], commands(h))
    same(u[36:], library(h))
    return u


def segment_search(t, idx, ref):
    q = len(ref) - 2
    # Unpruned window positions, each row stays within its original window.
    candidates = t[idx, 5:15, 5:8]
    for start in range(8 - q + 1):
        v = candidates[:, start : start + q + 2]
        sign = np.sign(v[:, 1:-1, 0]) == np.sign(ref[1, 0])
        if (sign.all(1) & (np.max(abs(v - ref), axis=1) <= U).all(1)).any():
            return True
    return False


def features(x, prev, command, last):
    return np.concatenate([x[..., :4], (x - prev)[..., [0, 4]], command, last], -1)


def verify_steps(t, df, fit, h, u, f):
    v = f["paths"]
    good = (
        np.isfinite(v).all(-1) & (v[..., 2] > 0) & (abs(v[..., :2]) < np.pi / 2).all(-1)
    )
    lo, hi = fit["bounds"]
    within = ((v[..., :4] >= lo) & (v[..., :4] <= hi)).all(-1)
    x = np.concatenate([np.broadcast_to(h[4:6, :5], (4, 252, 2, 5)), v], axis=2)
    cmds = np.broadcast_to(u, (4, 252, 15, 3))
    ids, j = f["witness"].transpose(3, 0, 1, 2)
    found = ids >= 0
    assert np.isin(ids[found], fit["train"]).all()
    assert (df["mode"].values[ids[found]] == 3).all() and (
        (j[found] >= 0) & (j[found] < 10)
    ).all()
    query = features(x[:, :, 2:16], x[:, :, :14], cmds[:, :, 1:], cmds[:, :, :14])
    a, b = ids[found], j[found]
    donors = features(
        t[a, 5 + b, :5], t[a, 3 + b, :5], t[a, 5 + b, 5:], t[a, 4 + b, 5:]
    )
    assert (abs(donors - query[found]) <= LIMIT).all()
    missing = ~found & good[:, :, :14]
    if missing.any():
        # Rebuild original unique (block, sample) keys without a spatial tree.
        idx = df.loc[fit["train"]]
        idx = idx.index[idx["mode"] == 3].to_numpy()
        ii = np.repeat(idx, 10)
        jj = np.tile(np.arange(10), len(idx))
        take = np.unique(
            np.c_[df.block.values[ii], df.k.values[ii] + jj], axis=0, return_index=True
        )[1]
        a, b = ii[take], jj[take]
        pool = features(
            t[a, 5 + b, :5], t[a, 3 + b, :5], t[a, 5 + b, 5:], t[a, 4 + b, 5:]
        )
        for q in query[missing]:
            assert not (abs(pool - q) <= LIMIT).all(1).any()
    bad = ~(good & within)
    bad[:, :, 1:] |= missing
    same(np.where(bad.any(-1), bad.argmax(-1), -1), f["step"])
    return int(found.sum())


def main():
    levels = integer_library()
    a, rows = cohort()
    df, t, _ = load("data")
    for sign in [-1, 1]:
        h = np.zeros((6, 8))
        h[5, 5] = sign * 0.2
        rebuild(h, levels)
    total = 0
    for d in DAYS:
        fit = load(f"fit{d}")
        same(fit["train"], df.index[df.day != d])
        train = df.loc[fit["train"]]
        idx = train.index[train["mode"] == 3].to_numpy()
        old = get(f"paths{d}")
        row = old["rows"][0]
        h = a["t"][row, :6]
        u = rebuild(h, levels)
        triple = old["triple"][0]
        assert len(set(triple)) == 3 and np.isin(triple, idx).all()
        for l, w in enumerate(triple):
            assert t[w, 5, 5] * h[5, 5] > 0
            assert (abs(t[w, 6:8, 5:] - u[12 * l, 1:3]) <= U).all()
            assert (
                abs(
                    features(t[w, 5, :5], t[w, 3, :5], t[w, 5, 5:], t[w, 4, 5:])
                    - features(h[5, :5], h[3, :5], h[5, 5:], h[4, 5:])
                )
                <= LIMIT
            ).all()
        with np.load(LOCAL / f"row{row}.npz") as f:
            total += verify_steps(t, df, fit, h, u[36:], f)
    store("check_steps", total=total, levels=levels)
    print("checked", total)


def all_witnesses():
    """Check every returned segment, including start/end zeros, and all missing cases."""
    levels = integer_library()
    a, rows = cohort()
    df, t, _ = load("data")
    count = 0
    for d in DAYS:
        allowed = (df.day.values != d) & (df["mode"].values == 3)
        idx = np.flatnonzero(allowed)
        for row in rows[a["day"][rows] == d]:
            h = a["t"][row, :6]
            u = rebuild(h, levels)[36:]
            with np.load(LOCAL / f"row{row}.npz") as f:
                segments = f["block"]
            checked = {}
            for leaf, (_, _, q, _, k, s, _) in enumerate(SPEC):
                w, j = segments[leaf]
                ref = u[leaf, k - 1 : k + q + 1]
                if w < 0:
                    if (q, s) not in checked:
                        checked[q, s] = segment_search(t, idx, ref)
                    assert not checked[q, s] and j == -1
                else:
                    assert allowed[w] and 1 <= j <= 9 - q
                    for pos in range(-1, q + 1):
                        actual = t[w, 5 + j + pos, 5:8]
                        assert (abs(actual - ref[pos + 1]) <= U).all()
                        if 0 <= pos < q:
                            assert actual[0] * s * h[5, 5] > 0
                    count += 1
    return count


if __name__ == "__main__":
    main()
