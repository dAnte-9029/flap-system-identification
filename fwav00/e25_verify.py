"""Rebuild templates and observations, then classify by total squared distance."""
import json
from itertools import product
from collections import defaultdict
import numpy as np
import pandas as pd
from e25_design import (
    LOCAL,
    OUT,
    ROOT,
    SEEDS,
    DAYS,
    load,
    LIMIT,
    close,
    frozen,
    reproduce,
)
from e25_trial import score


def verify_selection(x, t, paths, blocks):
    pool = x[x.S & (x["mode"] == 3)]
    qualified = []
    for i, r in pool.iterrows():
        good = True
        for s in [0, *SEEDS]:
            model = "P" if s else "N"
            a, b, h, l = [paths[i, model + k, s] for k in "ABHL"]
            close(a.path[:3], l.path[:3], 1e-5)
            close(h.path[:3], b.path[:3], 1e-5)
            close(b.path[0], l.path[0], 1e-5)
            good &= all(not p.fail and not p.outside and p.hits.all() for p in [a, b])
        if good:
            qualified.append(i)
    daylists = defaultdict(list)

    def features(i):
        a = t[x.at[i, "idx"], :6]
        return np.r_[a[5, :4], (a[5] - a[3])[[0, 4]], a[5, 5:], a[4, 5:]]

    for fid, rows in x.loc[qualified].groupby("fid"):
        opts = []
        for i, k in product(rows.index, repeat=2):
            if i >= k or x.at[i, "sign"] != x.at[k, "sign"]:
                continue
            if abs(int(x.at[k, "us"]) - int(x.at[i, "us"])) < 3200000:
                continue
            delta = features(i) - features(k)
            if abs(delta[6]) <= np.deg2rad(4):
                opts.append((np.sqrt(sum((delta / LIMIT) ** 2)), fid, i, k))
        if opts:
            daylists[rows.day.iloc[0]].append(min(opts))
    expected = []
    while len(expected) < 12 and any(daylists.values()):
        for d in sorted(daylists):
            if daylists[d] and len(expected) < 12:
                winner = min(daylists[d])
                expected.append(winner)
                daylists[d].remove(winner)
    assert len(expected) == len(blocks) == blocks.fid.nunique()
    assert len(set(blocks.i) | set(blocks.k)) == len(blocks) * 2
    for row, (dist, fid, i, k) in zip(blocks.itertuples(), expected):
        assert (row.fid, row.i, row.k, row.day, row.sign) == (
            fid,
            i,
            k,
            x.at[i, "day"],
            x.at[i, "sign"],
        )
        close(row.distance, dist)
        for field, models, plans in [
            ("common", [0, *SEEDS], "ABHL"),
            ("ng", [0], "AB"),
        ]:
            records = [
                paths[o, ("G" if field == "ng" else "P" if s else "N") + p, s]
                for o in (i, k)
                for s in models
                for p in plans
            ]
            assert getattr(row, field) == all(
                r.hits.all() and not r.fail and not r.outside for r in records
            )


def choice(v):
    return np.where(abs(v) <= 1e-9, 0, np.sign(v))


def distances(a, obs, c, n, p):
    q = 2 * a[..., None] * (obs - c)

    def cost(z):
        error = q - z
        increments = np.concatenate(
            [error[..., :1], error[..., 1:] - error[..., :-1]], -1
        )
        return np.stack([(error[..., -1] ** 2).sum(1), (increments**2).sum((1, 2))])

    return (cost(p) - cost(n)) / 2, q


def verify_trial(t, x, paths, blocks):
    results = pd.read_csv(OUT / "scenarios.csv")
    rates = defaultdict(list)
    maxerr = qerr = 0.0
    count = 0
    for job in pd.read_pickle(LOCAL / "templates.pkl"):
        name, held, pair = job["name"], job["held"], job["pair"]
        sub = blocks
        if job["group"] == "common":
            sub = blocks[blocks.common]
        if job["group"] in ("matched", "reference"):
            sub = blocks[blocks.ng]
        ids = sub[["i", "k"]].values.ravel()
        sign = x.loc[ids, "sign"].values[:, None]

        def y(m, k, s=0):
            return (
                np.rad2deg(
                    np.array([paths[i, m + k, s].path[:, 4] for i in ids], float)
                )
                * sign
            )

        def avg(k):
            return np.mean([y("P", k, s) for s in SEEDS if s != held], 0)

        lo, hi = pair[1], pair[0]
        n_left, n_right = y("N", hi), y("N", lo)
        other = lambda k: avg(k) if held else y("G", k)
        c = ((n_left + other(hi)) + (n_right + other(lo))) * 0.25
        dn = n_left - n_right
        dp = other(hi) - other(lo)
        ps = y("P", hi, held) - y("P", lo, held) if held else dp
        residual = sign * np.rad2deg(t[x.loc[ids, "idx"], 6:, 4]) - 0.5 * (
            avg("F") + y("N", "F")
        )
        with np.load(LOCAL / (name + ".npz")) as z:
            np.testing.assert_array_equal(ids, z["ids"])
            for k, v in zip(["dn", "dp", "other", "c"], [dn, dp, ps, c]):
                close(v, z[k])
        for scale in [1.0, 1.5] if held else [1.0]:
            for truth, d in [("N", dn), ("P" if held else "G", ps)]:
                with np.load(LOCAL / f"{name}_{scale}_{truth}.npz") as f:
                    a, obs = f["a"], f["visible"]
                    assert a.shape == (2 ** len(sub), len(ids)) and set(
                        np.unique(a)
                    ) == {-1, 1}
                    assert len(np.unique(a, axis=0)) == len(a)
                    assert not a.sum(0).any() and (a[:, ::2] == -a[:, 1::2]).all()
                    np.testing.assert_array_equal(a, -a[::-1])
                    # Replace every unobserved arm by NaN before passing a single outcome.
                    left = a[..., None] > 0
                    plus = np.where(left, c + scale * residual + d / 2, np.nan)
                    minus = np.where(~left, c + scale * residual - d / 2, np.nan)
                    visible = np.where(left, plus, minus)
                    close(visible, obs)
                    hidden_check = score(a, visible, c, dn, dp)
                    independent, q = distances(a, obs, c, dn, dp)
                    close(q.mean(0), d)
                    qerr = max(qerr, abs(q.mean(0) - d).max())
                    for j, key in enumerate(["endpoint", "time"]):
                        v = independent[j]
                        close(v, f[key])
                        close(hidden_check[key], f[key])
                        np.testing.assert_array_equal(choice(v), choice(f[key]))
                        np.testing.assert_array_equal(
                            choice(hidden_check[key]), choice(f[key])
                        )
                        maxerr = max(maxerr, abs(v - f[key]).max())
                        if job["group"] == "common" and key == "endpoint":
                            continue
                        (row,) = results[
                            (results.name == name)
                            & (results.scale == scale)
                            & (results.truth == truth)
                            & (results.readout == key)
                        ].itertuples()
                        correct = choice(v) * (1 if truth == "N" else -1)
                        rate = (correct.mean() + 1) / 2
                        assert (
                            row.blocks,
                            row.days,
                            row.assignments,
                            row.correct,
                            row.ties,
                        ) == (
                            len(sub),
                            sub.day.nunique(),
                            len(a),
                            sum(correct == 1),
                            sum(correct == 0),
                        )
                        close(row.rate, rate)
                        rates[job["group"], pair, key, scale].append(rate)
                        count += len(v)
            null = c + scale * residual + a[..., None] * (dn + dp) / 4
            for v in score(a, null, c, dn, dp).values():
                close(v, -v[::-1])
                assert (choice(v).mean() + 1) / 2 == 0.5
    worst = {key: min(values) for key, values in rates.items()}
    for row in pd.read_csv(OUT / "worst.csv").itertuples():
        close(row.W, worst[row.group, row.pair, row.readout, row.scale])
    decision = json.loads((OUT / "decision.json").read_text())
    delta = [
        100 * (worst["main", "BA", "time", l] - worst["main", "BA", "endpoint", l])
        for l in [1, 1.5]
    ]
    close(delta, decision["delta_pp"])
    assert len(results) == sum(map(len, rates.values()))
    # Check the actual frozen decision branch independently.
    assert (
        len(blocks) == 12
        and blocks.day.nunique() >= 4
        and blocks.common.all()
        and blocks.ng.all()
    )
    assert delta[0] >= 5 and delta[1] >= 0 and decision["advantage"] == "time"
    assert (
        max(worst.values()) < 0.8
        and not decision["eligible"]
        and decision["route"] == "observation_or_input"
    )
    return dict(
        score_max_abs=float(maxerr),
        q_max_abs=float(qerr),
        choices=count,
        delta_pp=delta,
        scenarios=len(results),
        main_W=[worst["main", "BA", k, 1] for k in ["endpoint", "time"]],
        null_N_share=0.5,
        hidden_arm_invariant=True,
    )


if __name__ == "__main__":
    df, t, x, paths = frozen()
    err = reproduce(x, paths)
    new = pd.read_pickle(LOCAL / "L.pkl")
    assert len(new) == 588 and not new.duplicated(["origin", "kind", "seed"]).any()
    for r in new.itertuples():
        paths[r.origin, r.kind, r.seed] = r
    blocks = pd.read_pickle(LOCAL / "blocks.pkl")
    verify_selection(x, t, paths, blocks)
    summary = verify_trial(t, x, paths, blocks)
    summary.update(
        E24_rows=1280,
        E24_max_abs=err,
        L_paths=len(new),
        blocks=len(blocks),
        days=blocks.day.nunique(),
        float64=1e-9,
        inference=1e-5,
    )
    print(summary)
    (OUT / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
