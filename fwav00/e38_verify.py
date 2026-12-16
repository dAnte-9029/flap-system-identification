"""Independent direct enumeration, causal executor and event counters."""
import json
from itertools import product
import numpy as np
import pandas as pd
from e38_replay import get, read, DAYS, same, OUT
from e38_plan import execute, learn

errors = []
targets = np.array(list(zip(range(1, 22), range(9, 30)))).flatten()


def close(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0, equal_nan=False)
    errors.append(float(np.max(np.abs(np.asarray(a) - b))))


def select(costs, p):
    scores = (costs <= 1) @ p
    loss = costs @ p
    ok = np.flatnonzero(scores.max() - scores <= 1e-9)
    return next(i for i in ok if loss[i] - loss[ok].min() <= 1e-9)


def enumerate_rules(x, c, p):
    result = c[5]
    rules = []
    for j in range(4, -1, -1):
        values = np.unique(x[j])
        cuts = sorted((values[:-1] + values[1:]) / 2, key=lambda v: (abs(v), v))
        opts = [(0, 0.0), (1, 0.0)] + [(2, v) for v in cuts]
        costs = np.vstack(
            [result, c[j], np.where(x[j] >= np.array(cuts)[:, None], c[j], result)]
        )
        win = select(costs, p)
        result = costs[win]
        rules.insert(0, opts[win])
    out = np.full(len(p), 5)
    for j, (k, v) in enumerate(rules):
        out[(out == 5) & ((k == 1) | ((k == 2) & (x[j] >= v)))] = j
    same(c[out, np.arange(len(p))], result)
    return np.array(rules), out, (result <= 1) @ p


def examples():
    c = np.full((6, 2), 2.0)
    c[0, 0] = c[5, 1] = 0
    p = np.array([0.5, 0.5])
    assert ((c <= 1) @ p).max() == 0.5
    for val, goal in ((1.0, 1.0), (0.0, 0.5)):
        x = np.tile([val, -val], (5, 1))
        rules, r, y = enumerate_rules(x, c, p)
        k, t, v = learn(x.T[None], c.T[None], p)
        same(k[0], rules[:, 0])
        close(t[0], rules[:, 1])
        assert y == goal == np.mean(v <= 1)
        if not val:
            assert r[0] == r[1]


def verify_fit(n, d, pol):
    cal = read(f"cal{d}")
    p, e = cal["p"], cal["residual"]
    terminal = n[:, None, 12:] + e[None, :, 12:]
    pairs = np.array(
        [
            (a * 12 + l, a * 12 + r)
            for a, l, r in product(range(3), range(12), range(12))
        ]
    )
    for t in range(0, 42, 2):
        costs = [
            np.maximum(
                abs(terminal[..., 0] - g) * 0.5, abs(terminal[..., 1]) * 0.1
            ).max(-1)
            for g in targets[t : t + 2]
        ]
        both = np.concatenate([costs[j][pairs[:, j]] for j in range(2)], axis=1)
        chosen = pairs[select(both, np.tile(p * 0.5, 2))]
        same(chosen, pol["b"][0, t : t + 2])
        for j, l in enumerate(chosen):
            start = l - l % 6
            u = n[start : start + 6]
            x = np.stack(
                [
                    (u[5, r - 2, 0] + e[:, r - 2, 0])
                    - u[r - 5, r - 2, 0]
                    + sum(u[r - 5, 12:, 0]) / 3
                    - targets[t + j]
                    for r in range(5, 10)
                ]
            )
            rule, r, y = enumerate_rules(x, costs[j][start : start + 6], p)
            same(rule[:, 0], pol["kind"][0, t + j])
            close(rule[:, 1], pol["theta"][0, t + j])
            same(r, pol["out"][0, t + j])
            close(y, pol["A"][0, t + j])
            close((costs[j][l] <= 1) @ p, pol["B"][0, t + j])
            close(np.bincount(r, weights=p, minlength=6), pol["pi"][0, t + j])


def check_stream(n, v, k, h):
    # Shape: 42 branches, six possible exits, 15 times, two coordinates.
    r = np.full(42, 10)
    for j in range(5):
        for i in np.flatnonzero(r == 10):
            x = (
                v[i, j, j + 3, 0]
                - n[i, j, j + 3, 0]
                + sum(n[i, j, 12:, 0]) / 3
                - targets[i]
            )
            if k[i, j] == 1 or (k[i, j] == 2 and x >= h[i, j]):
                r[i] = j + 5
        masked = v[:, 5, :, 0].copy()
        masked[:, j + 4 :] = np.nan
        replay = execute(lambda ix, b: masked[ix, b], n, targets, k, h) + 5
        same(np.minimum(replay, j + 6), np.minimum(r, j + 6))
    return r


def hits(z):
    ok = (np.abs(z[..., 0] - targets[:, None, None]) <= 2) & (np.abs(z[..., 1]) <= 10)
    count = np.zeros(ok.shape[:2], int)
    window = np.zeros_like(count, bool)
    for i in range(3, 15):
        count[~ok[:, :, i]] = 0
        count[ok[:, :, i]] += 1
        window |= count >= 3
    return count >= 3, window


def verify_mode(mode, common, policies):
    data = read("data")
    old = read("choices")
    records = get(mode)
    daily = pd.read_csv(OUT / "daily.csv").query("scoring==@mode").set_index("day")
    deleted = (
        pd.read_csv(OUT / "deletions.csv").query("scoring==@mode").set_index("removed")
    )
    summary = pd.read_csv(OUT / "summary.csv").set_index("scoring").loc[mode]
    rows = []
    i = 0
    for d, pol in policies.items():
        f = get(f"paths{d}")
        fact = read(f"facts{d}")
        prior = read(f"paths{d}")
        for z, origin in enumerate(pol["origin"]):
            row = np.flatnonzero(data["origin"] == origin).item()
            ix = np.flatnonzero(f["rows"] == row).item()
            ff = np.flatnonzero(fact["rows"] == row).item()
            old_ix = np.flatnonzero(old["origin"] == origin).item()
            bank = pol["b"][z] // 6

            def angle(a):
                return np.degrees(a[..., [4, 0]]) * data["sign"][row]

            n = angle(f["paths"][ix, 0]).reshape(6, 6, 15, 2)[bank]
            same(n, common["n"][i].reshape(6, 6, 15, 2)[bank])
            for s in range(3):
                shift = (
                    0
                    if mode == "raw"
                    else angle(data["t"][row, 6:, :5]) - angle(fact["paths"][ff, s + 1])
                )
                v = angle(f["paths"][ix, s + 1]).reshape(6, 6, 15, 2)[bank] + shift
                y, w = hits(v)
                same(y, records["y"][i, s])
                same(w, records["w"][i, s])
                exits = dict(
                    B=pol["b"][z] % 6 + 5,
                    Z=check_stream(n, v, np.full((42, 5), 2), np.zeros((42, 5))),
                    A=check_stream(n, v, pol["kind"][z], pol["theta"][z]),
                )
                values = {}
                for key, r in exits.items():
                    same(r, records[key][i, s])
                    yy, ww = [a[np.arange(42), r - 5] for a in (y, w)]
                    for suffix, g in [("Y", yy), ("W", ww)]:
                        same(g, records[key + suffix][i, s])
                    values[key] = yy, ww
                l = (
                    angle(prior["paths"][ix, s + 1, old["pair"][old_ix, 1].flatten()])
                    + shift
                )
                values["L"] = [a[:, 0] for a in hits(l[:, None])]
                oracle = y.max(1)
                mixture = np.einsum("ij,ij->i", y, pol["pi"][z])
                same(oracle, records["O"][i, s])
                close(mixture, records["M"][i, s])
                a, b = values["A"][0], values["B"][0]
                diff = exits["A"] - exits["B"]
                item = dict(
                    day=d,
                    O=oracle.mean(),
                    M=mixture.mean(),
                    recovered=(a & ~b).mean(),
                    lost=(b & ~a).mean(),
                    earlier=(diff < 0).mean(),
                    later=(diff > 0).mean(),
                    unchanged=(diff == 0).mean(),
                    fail_all=(y.sum(1) == 0).mean(),
                    pass_all=(y.sum(1) == 6).mean(),
                    mixed=(y.max(1) != y.min(1)).mean(),
                    cal_A=pol["A"][z].mean(),
                    cal_B=pol["B"][z].mean(),
                )
                for key, (yy, ww) in values.items():
                    item.update(
                        {
                            key + "_" + name: val.mean()
                            for name, val in dict(
                                S=yy,
                                W=ww,
                                dualY=yy.reshape(-1, 2).min(1),
                                dualW=ww.reshape(-1, 2).min(1),
                                shallow=yy[::2],
                                deep=yy[1::2],
                                transient=ww & ~yy,
                            ).items()
                        }
                    )
                item.update(
                    G=item["recovered"] - item["lost"],
                    A_Z=item["A_S"] - item["Z_S"],
                    A_M=item["A_S"] - item["M"],
                    room=item["O"] - item["B_S"],
                    cal_G=item["cal_A"] - item["cal_B"],
                    Z_B=item["Z_S"] - item["B_S"],
                )
                rows.append(item)
            i += 1
    table = pd.DataFrame(rows).groupby("day").mean()
    for d in table.index:
        close(table.loc[d].values, daily.loc[d, table.columns].values)
        close(table.drop(d).mean().values, deleted.loc[d, table.columns].values)
    close(table.mean().values, summary[table.columns].astype(float).values)
    return table


def main():
    examples()
    common = get("common")
    policies = {d: get(f"policy{d}") for d in DAYS}
    for d, pol in policies.items():
        verify_fit(common["n"][common["day"] == d][0], d, pol)
    a, b = [verify_mode(mode, common, policies) for mode in ("offset", "raw")]
    decision = json.loads((OUT / "decision.json").read_text())
    assert (
        decision["coverage"]
        and a.room.mean() > 0.01
        and a.G.mean() < 0.01
        and b.G.mean() > 1e-9
    )
    assert sum(a.G > 1e-9) == decision["positive_days"] == 4
    close(min(a.drop(d).G.mean() for d in DAYS), decision["min_deleted"])
    assert (
        a.Z_B.mean() > 0
        and b.Z_B.mean() > 0
        and a.Z_dualW.mean() < a.B_dualW.mean()
        and a.cal_G.mean() >= 0.01
    )
    assert not decision["passed"] and decision["route"] == "B_exit_bias"
    result = dict(
        solver_origins=len(policies),
        solver_centers=147,
        solver_branch_steps=1470,
        scoring_cells_per_mode=len(common["day"]) * 126,
        discrete_mismatches=0,
        max_abs=max(errors),
        tolerance=1e-9,
        native_atol_rtol=1e-5,
        masked_future=True,
        label_swap=True,
        synthetic=dict(fixed=0.5, separable=1, identical=0.5),
        route=decision["route"],
    )
    print(result)
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
