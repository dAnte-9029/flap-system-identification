"""Settle locked plans and compute equal-day reachability and opportunity."""
import json
import numpy as np
import pandas as pd
from e30_eval import dataset
from e33_plan import selected, endpoints, CENTERS, EPS, read
from e33_replay import OUT, LOCAL, same, lock

NAMES = ["Pair", "Mid"]


def geometry(end, gap):
    # origin, seed, center, branch, leaf
    goals = CENTERS[:, None] + np.array([-gap, gap]) / 2
    hit = (abs(end[:, :, None, None, :, 0] - goals[..., None]) <= 2) & (
        abs(end[:, :, None, None, :, 1]) <= 10
    )
    assert not hit.all(3).any()

    def shared(groups):
        return hit.reshape(*hit.shape[:-1], groups, -1).any(-1).all(3)

    shallow, deep = hit.any(-1).transpose(3, 0, 1, 2)
    A = shallow & deep
    Y = shared(3)
    F = Y.any(-1)
    Z = shared(9).any(-1)
    assert (Z <= F).all() and (F <= A).all()
    return (
        hit,
        Y,
        dict(
            shallow=shallow,
            deep=deep,
            A=A,
            F=F,
            Z=Z,
            unreachable=~A,
            early=A & ~F,
            main_only=F & ~Z,
        ),
    )


def settle(hit, Y, plans):
    metrics = {}
    saved = {}
    for j, name in enumerate(NAMES):
        pair = plans["pairs"][:, j, None]
        a = pair[..., 0] // 9
        choice = np.broadcast_to(pair, hit.shape[:-1])
        actual = np.take_along_axis(hit, choice[..., None], -1)[..., 0]
        q = np.take_along_axis(Y, a[..., None], -1)[..., 0]
        both = actual.all(-1)
        assert (both <= q).all()
        saved[name] = actual
        metrics[name] = dict(
            Q=q,
            P_hit=both,
            shallow=actual[..., 0],
            deep=actual[..., 1],
            zero=plans["prob"][:, j] == 0,
            **{f"a{k}": a == k for k in range(3)},
        )
    diff = plans["pairs"][:, 0, :, 0] // 9 != plans["pairs"][:, 1, :, 0] // 9
    same(
        saved["Pair"].transpose(0, 2, 1, 3)[~diff],
        saved["Mid"].transpose(0, 2, 1, 3)[~diff],
    )
    return metrics, diff, saved


def opportunity(y, days, group):
    daily = np.stack([y[days == d].mean(0) for d in group])
    U = np.mean([y[days == d].max(-1).mean() for d in group])
    B = daily.mean(0).max(-1).mean()
    return dict(U=U, B=B, G=U - B)


def route(covered, passed, r, rows):
    if not covered:
        return "library"
    if passed[0] != passed[1]:
        return "disturbance"
    if not passed[0]:
        return "duration" if r["early"] > r["F"] else "constraints"
    w = max(rows, key=lambda x: (x["Q"], x["planner"] == "Mid"))
    if w["Q"] <= r["B"]:
        return "information"
    return "feedback" if w["suffix_loss"] > w["prefix_loss"] else "benchmark"


def main():
    _, _, sub = selected()
    plans = read(LOCAL / "plans.npz")
    same(plans["origin"], sub.index)
    days = sub.day.to_numpy()
    group = np.unique(days)
    covered = (
        len(sub) >= 100
        and sub.fid.nunique() >= 20
        and sum(len(g) >= 3 and g.fid.nunique() >= 2 for _, g in sub.groupby("day"))
        >= 5
    )
    _, _, p, _, f, y, idx, _ = dataset()
    loc = pd.Index(p["origin"][idx]).get_indexer(sub.index)
    assert min(loc) >= 0
    same(p["idx"][idx[loc]], sub.idx)
    raw = endpoints(sub, [17, 29, 43])
    shift = (y[idx[loc], 9] - f[1:, idx[loc], 9]).transpose(1, 0, 2)
    lock("ends", origin=sub.index, raw=raw, shift=shift)
    summary = []
    planners = []
    daily = []
    deletes = []
    passed = []
    for mode, gap, end in [
        ("offset", 8, raw + shift[:, :, None]),
        ("raw", 8, raw),
        ("offset", 6, raw + shift[:, :, None]),
        ("offset", 10, raw + shift[:, :, None]),
    ]:
        hit, Y, geom = geometry(end, gap)

        def avg(v, ds=group):
            return np.mean([v[days == d].mean() for d in ds])

        row = dict(
            scoring=mode,
            gap=gap,
            cells=Y[..., 0].size,
            **{k: avg(v) for k, v in geom.items()},
        )
        summary.append(row)
        if gap != 8:
            continue
        metrics, diff, saved = settle(hit, Y, plans)
        lock(mode, Y=Y, **geom, **saved)
        ys = Y.mean(1)
        row.update(opportunity(ys, days, group))
        row["seed_gap"] = row["F"] - row["U"]
        assert 0 <= row["B"] <= row["U"] + EPS and row["seed_gap"] >= -EPS
        for name, m in metrics.items():
            r = dict(scoring=mode, planner=name, **{k: avg(v) for k, v in m.items()})
            r.update(
                seed_gap=row["seed_gap"],
                prefix_loss=row["U"] - r["Q"],
                suffix_loss=r["Q"] - r["P_hit"],
                Q_minus_B=r["Q"] - row["B"],
            )
            assert (
                abs(
                    row["F"]
                    - r["P_hit"]
                    - sum(r[k] for k in ["seed_gap", "prefix_loss", "suffix_loss"])
                )
                < EPS
            )
            planners.append(r)
        row.update(
            disagree=avg(diff), hit_delta=planners[-2]["P_hit"] - planners[-1]["P_hit"]
        )
        for d in group:
            rec = dict(
                scoring=mode,
                day=d,
                starts=sum(days == d),
                **{k: avg(v, [d]) for k, v in geom.items()},
                **opportunity(ys, days, [d]),
                disagree=avg(diff, [d]),
            )
            for name, m in metrics.items():
                for k, v in m.items():
                    rec[name + "_" + k] = avg(v, [d])
            rec["hit_delta"] = rec["Pair_P_hit"] - rec["Mid_P_hit"]
            daily.append(rec)
            deletes.append(
                dict(
                    scoring=mode, removed=d, **opportunity(ys, days, group[group != d])
                )
            )
        row["min_deleted"] = min(v["G"] for v in deletes if v["scoring"] == mode)
        passed.append(bool(row["G"] >= 0.05 and row["min_deleted"] >= 0.03))
    decision = dict(
        coverage=bool(covered),
        offset_pass=passed[0],
        raw_pass=passed[1],
        route=route(covered, passed, summary[0], planners[:2]),
    )
    for name, rows in zip(
        ["summary", "planners", "daily", "deletions"],
        [summary, planners, daily, deletes],
    ):
        pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(decision)


if __name__ == "__main__":
    main()
