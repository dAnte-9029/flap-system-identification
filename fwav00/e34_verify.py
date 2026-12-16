"""Audit against E33 and reconstruct all decisions without the E34 scorer."""
import json
import numpy as np
import pandas as pd
from e33_plan import selected, calibration, endpoints, read
from e27_solve import ROOT as E24
from e34_lock import LOCK, BASE, LOCAL, OUT, M, DAYS, same

errors = []


def close(a, b):
    x, y = np.asarray(a, float), np.asarray(b, float)
    np.testing.assert_allclose(x, y, atol=1e-9, rtol=0, equal_nan=False)
    errors.append(float(abs(x - y).max()))


def table(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


def baseline():
    for name, index in [
        ("summary", ["scoring"]),
        ("planners", ["scoring", "planner"]),
        ("deletions", ["scoring", "removed"]),
    ]:
        old = pd.read_csv(OUT.with_name("diagnostics_e33") / (name + ".csv"))
        if name == "summary":
            old = old[old.gap == 8]
        old = old.set_index(index)
        new = (
            table("baseline" if name == "summary" else name)
            .query("weight=='w0'")
            .set_index(index)
        )
        close(new.loc[old.index, old.columns], old)


def sources(data):
    t, x, sub = selected()
    same(sub.index, data["origin"])
    for key in ["idx", "fid", "sign", "day"]:
        same(sub[key], data[key])
    plans = read(BASE / "plans.npz")
    ends = read(BASE / "ends.npz")
    for cache in [plans, ends]:
        same(cache["origin"], sub.index)
    native = endpoints(sub, [0, 17, 29, 43])
    same(native[:, 0], plans["n"])
    same(native[:, 1:], ends["raw"])
    banks = calibration(t, x)
    for d, g in sub.groupby("day"):
        fact = pd.read_pickle(E24 / f"paths{d}.pkl")
        fact = fact[fact.kind == "PF"].set_index(
            ["origin", "seed"], verify_integrity=True
        )
        p, e = banks[d]
        for origin, row in g.iterrows():
            i = sub.index.get_loc(origin)
            for j, seed in enumerate([17, 29, 43]):
                pred = fact.at[(origin, seed), "path"][9, [4, 0]].astype(float)
                shift = row.sign * (
                    np.degrees(t[row.idx, 15, [4, 0]]) - np.degrees(pred)
                )
                close(shift, ends["shift"][i, j])
            # Independently form the union of each prefix's feasible scenarios.
            ok = np.zeros((len(p), 21), bool)
            for block in np.split(plans["n"][i], 3):
                yaw = block[:, 0] + e[:, 0, None]
                level = abs(block[:, 1] + e[:, 1, None]) <= 10
                z = yaw[:, :, None] - M
                ok |= ((abs(z + 4) <= 2) & level[:, :, None]).any(1) & (
                    (abs(z - 4) <= 2) & level[:, :, None]
                ).any(1)
            close(np.average(ok, axis=0, weights=p), data["s"][i])
    return plans, ends


def marginals(data, weights):
    records = []
    for j, d in enumerate(DAYS):
        mask = data["day"] == d
        n = int(mask.sum())
        row = dict(
            day=d,
            starts=n,
            flights=len(set(data["fid"][mask])),
            iterations=data["iterations"][j],
        )
        for name, w in weights.items():
            a = w[mask]
            row[name + "_row"] = abs(a.sum(1) - 1 / n).max()
            row[name + "_column"] = abs(a.sum(0) - 1 / 21).max()
            assert max(row[name + "_row"], row[name + "_column"]) <= (
                1e-8 if name == "star" else 1e-12
            )
            assert a.min() >= 0
            if name == "wN":
                assert a.min() > 0
                # Entropic stationarity: log(wN) - score/epsilon is additive.
                h = np.log(a) - 10 * data["s"][mask]
                close(h - h[:, 0, None], np.broadcast_to(h[0] - h[0, 0], a.shape))
                row["effective_centers"] = np.mean(1 / np.sum((a * n) ** 2, axis=1))
                row["min_weight"] = a.min()
            if name == "w0" or d == 11:
                close(a, np.full_like(a, 1 / (21 * n)))
        records.append(row)
    pd.DataFrame(records).to_csv(OUT / "marginals.csv", index=False)


def intervals(end):
    # Union over all 729 ordered intervals, retaining the prefix label.
    leaf = np.arange(27)
    y = np.zeros((147, 3, 21, 3), bool)
    A = np.zeros(y.shape[:-1], bool)
    codes = np.zeros_like(A, int)
    for i, s in np.ndindex(147, 3):
        yaw, roll = end[i, s].T
        left = yaw[:, None]
        right = yaw[None, :]
        low = np.maximum(left + 2, right - 6)
        high = np.minimum(left + 6, right - 2)
        level = abs(roll) <= 10
        valid = (low <= high) & level[:, None] & level[None, :]
        feasible = (low[..., None] <= M) & (high[..., None] >= M) & valid[..., None]
        A[i, s] = feasible.any((0, 1))
        for a in range(3):
            group = leaf // 9 == a
            y[i, s, :, a] = feasible[group][:, group].any((0, 1))
        if A[i, s].any():
            codes[i, s] = np.where(y[i, s].any(1), 7, np.where(A[i, s], 6, 5))
        elif np.any(valid & (np.maximum(5, low) <= np.minimum(25, high))):
            codes[i, s] = 4
        elif valid.any():
            codes[i, s] = 3
        elif (low <= high).any():
            codes[i, s] = 2
        elif yaw.max() - yaw.min() >= 4:
            codes[i, s] = 1
    return A, y, codes


def check_planners(plans, end, Y, w, mode, key, B, F):
    rows = (
        table("planners").query("weight==@key and scoring==@mode").set_index("planner")
    )
    old = read(BASE / (mode + ".npz"))
    i, s, m = np.indices((147, 3, 21))
    for j, name in enumerate(("Pair", "Mid")):
        picks = plans["pairs"][i, j, m]
        same(picks[..., 0] // 9, picks[..., 1] // 9)
        same(picks[:, 0], picks[:, 1])
        same(picks[:, 1], picks[:, 2])
        chosen = end[i[..., None], s[..., None], picks]
        hit = (abs(chosen[..., 0] - (M[m, None] + [-4, 4])) <= 2) & (
            abs(chosen[..., 1]) <= 10
        )
        same(hit, old[name])
        Q = np.sum(w * Y[i, s, m, picks[..., 0] // 9].mean(1)) / 7
        ph = np.sum(w * hit.all(3).mean(1)) / 7
        close(
            [Q, ph, Q - B, ph / F],
            rows.loc[name, ["Q", "P_hit", "Q_minus_B", "hit_over_F"]],
        )


def manual(Y, day, w, dates):
    # Explicitly compare all three possible prefix choices at each center.
    use = np.isin(day, dates)
    mass = w[use] / len(dates)
    votes = Y[use].sum(1)
    alternatives = [votes[..., a] * mass / 3 for a in range(3)]
    B = sum(max(v[:, m].sum() for v in alternatives) for m in range(21))
    U = np.maximum.reduce(alternatives).sum()
    F = (Y[use].any(3).sum(1) * mass).sum() / 3
    assert -1e-12 <= B <= U + 1e-12 and U <= F + 1e-12
    return np.array([F, U, B, U - B])


def main():
    data = read(LOCK)
    weights = {k: data[k] for k in ("w0", "wN")}
    weights["star"] = read(LOCAL / "solver.npz")["w"]
    marginals(data, weights)
    plans, ends = sources(data)
    baseline()
    decision = json.loads((OUT / "decision.json").read_text())
    summary = table("summary").set_index(["scoring", "weight"])
    daily = table("daily").set_index(["scoring", "weight", "day"])
    deletions = table("deletions").set_index(["scoring", "weight", "removed"])
    conditions = table("conditions").set_index(["scoring", "weight", "test"])
    cols = ["F", "U", "B", "G"]
    margins = {k: [] for k in weights}
    for mode in ("offset", "raw"):
        end = ends["raw"].copy()
        if mode == "offset":
            end += ends["shift"][:, :, None]
        A, Y, codes = intervals(end)
        old = read(BASE / (mode + ".npz"))
        work = read(LOCAL / (mode + ".npz"))
        same(codes, work["codes"])
        same(A, old["A"])
        same(Y, old["Y"])
        same(Y, work["Y"])
        same(Y.any(3), work["F"])
        yaw = end[:, :, :, 0, None]
        free = (abs(yaw - (M - 4)) <= 2).any(2) & (abs(yaw - (M + 4)) <= 2).any(2)
        same(free & ~A, work["rescue"])
        base = manual(Y, data["day"], weights["w0"], DAYS)[0]
        for key, w in weights.items():
            full = manual(Y, data["day"], w, DAYS)
            close(full, summary.loc[(mode, key), cols])
            if key != "star":
                check_planners(plans, end, Y, w, mode, key, full[2], full[0])
            values = {"delta_F": (full[0] - base, 1 / 21), "G": (full[3], 0.05)}
            for d in DAYS:
                close(manual(Y, data["day"], w, [d]), daily.loc[(mode, key, d), cols])
                leave = manual(Y, data["day"], w, sorted(set(DAYS) - {d}))
                close(leave, deletions.loc[(mode, key, d), cols])
                values[f"G_without_{d}"] = (leave[3], 0.03)
            for label, (value, tau) in values.items():
                close(
                    [value, tau, value - tau],
                    conditions.loc[
                        (mode, key, label), ["value", "threshold", "margin"]
                    ],
                )
                margins[key].append(value - tau)
    for key, v in margins.items():
        assert len(v) == 18
        close(min(v), decision["R"][key])
    assert min(margins["wN"]) < 0 < min(margins["star"])
    assert decision["route"] == "prediction_and_disturbance"
    cert = decision["certificate"]
    assert max(abs(min(margins["star"]) - cert[k]) for k in ("primal", "dual")) <= 1e-8
    result = dict(
        e33_reproduced=["summary_gap8", "deletions", "planners"],
        n_scores=3087,
        interval_cells=18522,
        ordered_pairs_per_cell=729,
        conditions=54,
        G_recomputed=len(summary) + len(deletions) + len(daily),
        discrete_mismatches=0,
        max_abs_error=max(errors),
        atol=1e-9,
        lp_atol=1e-8,
        input_isolation="N-only file allowlist in e34_lock, exact locked-array comparison on rerun",
    )
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
