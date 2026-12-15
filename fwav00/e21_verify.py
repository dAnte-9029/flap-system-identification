"""Independent checks on saved predictions, without importing production scoring."""
import json
import numpy as np
import pandas as pd
from e21_run import DAYS, OUT, load
from e21_models import Model
from e21_support import plans


def close(a, b, tol=1e-9):
    np.testing.assert_allclose(a, b, atol=tol, rtol=tol)


def check_fit(df, t, d, f):
    idx = np.flatnonzero(df.day != d)
    np.testing.assert_array_equal(idx, f["train"])
    assert 26 not in set(df.fid) and d not in f["days"] and 14 in f["days"]
    assert len(f["loss"]) == 1000 and np.isfinite(f["loss"]).all()
    moments = []
    for day, rows in df.loc[idx].groupby("day"):
        x = t[rows.index]
        frames = np.delete(x[:, 3:15], 4, axis=2)
        frames = np.insert(frames, 4, np.diff(x[:, 2:15, 4]), axis=2)
        mult = np.array([1, 2] + [3] * 8 + [2, 1]) / 30
        y = np.diff(x[:, 5:, :5], axis=1)
        moments.append(
            [np.average(z.mean(0), axis=0, weights=mult) for z in [frames, frames**2]]
            + [y.mean((0, 1)), (y * y).mean((0, 1)), ((x[:, 6:, :5] - x[:, 5:6, :5]) ** 2).mean(0)]
        )
    mu, m2, b, b2, rms = [np.mean(v, 0) for v in zip(*moments)]
    for a, c in zip(f["stats"], [mu, np.sqrt(m2 - mu**2), b, np.sqrt(b2 - b**2)]):
        close(a, c)
    close(f["rms"], np.sqrt(rms))
    for a, op in zip(f["bounds"], [np.min, np.max]):
        close(a, op(t[idx, 5:15, :4], axis=(0, 1)))


def check_prefix(row, t, f, saved):
    x = t[row.idx, :6].copy()
    u, paths = saved
    close(plans(x), u)
    for m in "GN":
        tol = 1e-9 if m == "G" else 1e-5
        left, right = Model(f, m), Model(f, m)
        hist = x[:, :5], x[:5, 5:]
        left.reset(hist, row["mode"])
        right.reset(hist, row["mode"])
        for j in range(10):
            for a, model, cmd in zip("AB", [left, right], u):
                state, ok = model.step(cmd[j])
                assert ok
                close(state, paths[m + a][0][j], tol)
        close(paths[m + "A"][0][0], paths[m + "B"][0][0], tol)
        for a, cmd in zip("AB", u):
            path, ok = left.rollout(hist, row["mode"], cmd)
            assert ok
            close(path, paths[m + a][0], tol)
            for j in range(1, 10):
                changed = cmd.copy()
                changed[j:] = 0
                changed[j:, 0] = -0.5 * cmd[0, 0]
                close(right.rollout(hist, row["mode"], changed)[0][:j], path[:j], tol)


def direct(df, t, row, saved, neighbors):
    """Brute force over windows including duplicates, then unique physical keys."""
    u, paths = saved
    ids = df.index[(df.day != row.day) & (df["mode"] == row["mode"])].values
    start = t[row.idx, :6]

    def controls(x, y):
        return (
            (abs(np.rad2deg(x[:, 0] - y[0])) <= 4)
            & (abs(np.rad2deg(x[:, 1] - y[1])) <= 3)
            & (abs(x[:, 2] - y[2]) <= 0.07)
        )

    def match(i, k, x, prev, cmd, last):
        a = t[i, k]
        delta = a - t[i, k - 2]
        keep = controls(a[:, 5:], cmd) & controls(t[i, k - 1, 5:], last)
        for j, limit in enumerate([np.deg2rad(8), np.deg2rad(5), 1, 0.6]):
            keep &= abs(a[:, j] - x[j]) <= limit
        for j, limit in [(0, 8), (4, 5)]:
            keep &= abs(np.rad2deg(delta[:, j] - (x[j] - prev[j]))) <= limit
        return keep

    for cmd, found in zip(u, neighbors[0]):
        keep = match(ids, 5, start[5], start[3], cmd[0], start[4, 5:])
        keep &= np.sign(t[ids, 5, 5]) == np.sign(cmd[0, 0])
        for j in [1, 2]:
            keep &= controls(t[ids, 5 + j, 5:], cmd[j])
        np.testing.assert_array_equal(ids[keep], found)
    i = np.tile(ids, 10)
    k = np.repeat(np.arange(5, 15), len(ids))

    def keys(a, j):
        return set(zip(df.block.values[a], df.k.values[a] + j))

    for key, (path, _, _) in paths.items():
        cmd = u["AB".index(key[1])]
        x = np.vstack([start[:, :5], path])
        for j, found in enumerate(neighbors[1][key], 1):
            ok = match(i, k, x[5 + j], x[3 + j], cmd[j], cmd[j - 1])
            assert keys(i[ok], k[ok] - 5) == keys(*found.T)


def facts(ev, t):
    table = pd.read_csv(OUT / "facts.csv")
    q = load("frozen").set_index("model")
    scores = {}
    for d in DAYS:
        data = load(f"facts{d}")
        for name in ["O", "GF", "GC", "NF", "NC"]:
            for mid in [False, True]:
                b = ev[(ev.day == d) & (ev.mid | (not mid))]
                paths = np.stack([data[i, name][0] for i in b.index])
                assert (
                    np.isfinite(paths).all()
                    and (paths[:, :, 2] > 0).all()
                    and (abs(paths[:, :, :2]) < np.pi / 2).all()
                )
                diff = paths - t[b.idx, 6:, :5]
                diff[:, :, [0, 4]] = np.rad2deg(diff[:, :, [0, 4]])
                mse = np.concatenate(
                    [(diff**2).mean((0, 1))[[0, 4, 2]], (diff[:, -1] ** 2).mean(0)[[0, 4, 2]]]
                )
                sample = "mid" if mid else "all"
                r = table[(table.kind == name) & (table.day == d) & (table["sample"] == sample)].iloc[0]
                assert r.n == len(b) and not r.fail
                close(np.sqrt(mse), r.iloc[2:8].to_numpy(float))
                if mid:
                    scores.setdefault(name, []).append(mse)
    passed = []
    for m in "GN":
        f, c, o = [np.array(scores[key]) for key in [m + "F", m + "C", "O"]]
        gain = (c[:, :2] - f[:, :2]).sum(1)
        j = np.flatnonzero(gain.max() - gain <= 1e-9)[0]
        rest = np.delete(gain, j).mean()
        wins = sum(gain > 1e-9)
        checks = (o - f).mean(0)[[0, 1, 4]] > 1e-9
        good = (
            checks.all()
            and f[:, 2].mean() <= 1.25**2 * o[:, 2].mean()
            and wins >= 6
            and gain.mean() > 1e-9
            and rest > 1e-9
        )
        close([gain.mean(), rest], q.loc[m, ["gain", "rest"]].to_numpy(float))
        assert (wins, DAYS[j], good) == tuple(q.loc[m, ["wins", "best", "passed"]])
        passed.append(good)
    return all(passed)


def risk(cost):
    a, b = cost[:, 0] - cost[:, 1]
    return np.where(a * b < 0, np.minimum(abs(a), abs(b)), 0.0)


def decision(paths, sign, v):
    y, r = np.array([[np.rad2deg(paths[m + a][0][-1, [4, 0]]) for a in "AB"] for m in "GN"]).transpose(
        2, 0, 1
    )
    y *= sign
    all_cost = []
    for heading in [y, y - y.mean(1)[:, None] + y.mean()]:
        j = np.stack([abs(heading - g) + abs(r) / 4 for g in np.linspace(0, 30, 121)], axis=2)
        all_cost.append(j)
    j, center = all_cost
    values = risk(j)
    close(values, risk(j[:, ::-1]))
    close(values, v["R"])
    close(values.max(), v["W"])
    close(risk(center), v["aligned"])
    delta = j[:, 0] - j[:, 1]
    np.testing.assert_array_equal(delta > 1e-9, v["choice"])
    tie = np.min(abs(delta), 0) <= 1
    np.testing.assert_array_equal(tie, v["tie"])
    np.testing.assert_array_equal(~tie & (values == 0), v["agree"])
    space = all(max(z) > 1 and min(z) < -1 for z in delta)
    assert space == v["space"]
    return values.max(), space, np.mean(values > 1), np.mean((values > 1) & (risk(center) <= 1))


def main():
    assert risk(np.array([[0, 3], [2, 0]])) == 2 and risk(np.array([[0, 3], [0, 2]])) == 0
    assert not risk(np.array([[0, 1], [2, 0]])) > 1
    df, t, ev = load("data")
    a = load("support")
    passed = facts(ev, t)
    scores = load("scores")
    report, curve = load("result")
    records = []
    checked = []
    for d in DAYS:
        f = load(f"fit{d}")
        check_fit(df, t, d, f)
        sims = load(f"sims{d}")
        donors = load(f"donors{d}")
        sub = ev[(ev.day == d) & (abs(t[ev.idx, 5, 5]) < np.deg2rad(16))]
        assert set(sub.index) == set(sims) == set(donors) == set(a[a.day == d].index)
        first = sub.index.min()
        check_prefix(sub.loc[first], t, f, sims[first])
        seen = set()
        for i, row in sub.sort_index().iterrows():
            u, paths = sims[i]
            cmd = np.tile(t[row.idx, 5, 5:], (2, 10, 1))
            cmd[:, :, 0] *= np.array(
                [[1, 0.5, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0.5, 0, 0, 0, 0, 0, 0]]
            )
            close(u, cmd)
            (early, late), hits = donors[i]
            indices = np.concatenate([early, late] + [p[:, 0] for seq in hits.values() for p in seq])
            assert not np.any(df.day.values[indices] == d) and not np.any(df.fid.values[indices] == 26)
            pair = any(x != y for x in early for y in late)
            for key, (p, ok, out) in paths.items():
                assert (
                    ok
                    and np.isfinite(p).all()
                    and (p[:, 2] > 0).all()
                    and (abs(p[:, :2]) < np.pi / 2).all()
                )
                assert (
                    not out and (p[:, :4] >= f["bounds"][0]).all() and (p[:, :4] <= f["bounds"][1]).all()
                )
                assert len(hits[key]) == 9
                missing = [j + 1 for j, z in enumerate(hits[key]) if z.size == 0]
                assert a.loc[i, key] == min(missing, default=0)
            steps = all(len(p) > 0 for seq in hits.values() for p in seq)
            keep = pair and steps
            assert (pair, steps, keep) == tuple(a.loc[i, ["both", "steps", "S"]])
            if keep not in seen:
                direct(df, t, row, sims[i], donors[i])
                checked.append((d, keep))
                seen.add(keep)
            w, space, rate, removed = decision(paths, row.sign, scores[i])
            records.append(
                dict(
                    day=d,
                    fid=row.fid,
                    S=keep,
                    W=w,
                    space=space,
                    rate=rate,
                    gone=removed,
                    A=len(early) > 0,
                    B=len(late) > 0,
                    pair=pair,
                    steps=steps,
                )
            )
    frame = pd.DataFrame(records)
    daily = []
    weights = []
    adequate = 0
    cov = pd.read_csv(OUT / "coverage.csv")
    for d, h in frame.groupby("day"):
        b = h[h.S]
        q = sum(b.W > 1)
        n = len(h)
        k = len(b)
        row = cov[(cov.day == d) & (cov["mode"] == 0)].iloc[0]
        assert (n, h.A.sum(), h.B.sum(), h.pair.sum(), h.steps.sum(), k, b.fid.nunique(), q) == tuple(
            row[["n", "A", "B", "both", "paths", "S", "S_flights", "q"]]
        )
        adequate += int(k >= 3 and b.fid.nunique() >= 2)
        daily.append([q / k, q / n, (q + n - k) / n, b.space.mean(), b.rate.mean(), b.gone.mean()])
        weights.extend((w, 1 / k) for w in b.W)
    main, low, high, space, grid, gone = np.mean(daily, 0)
    quant = []
    for p in [0.5, 0.9]:
        acc = 0
        for w, weight in sorted(weights):
            acc += weight
            if acc >= p * len(daily):
                quant.append(w)
                break
    rebuilt = dict(
        main=main,
        lower=low,
        upper=high,
        space=space,
        grid=grid,
        fraction=gone / grid,
        median=quant[0],
        p90=quant[1],
        maximum=max(weights)[0],
    )
    for key, value in rebuilt.items():
        close(value, report[key])
    route = (
        1
        if not passed
        else 2
        if len(weights) < 20 or adequate < 4
        else 3
        if sum(z[0] > 0 for z in daily) >= 2
        else 4
        if space < 0.5
        else 5
    )
    assert route == report["route"] and len(weights) == report["n"]
    audit = dict(
        folds=7,
        prefix_tests=7,
        direct_comparisons=len(checked),
        events=len(frame),
        supported=len(weights),
        route=route,
        qualified=bool(passed),
        **rebuilt,
    )
    print(audit)
    (OUT / "verification.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
