"""Check timing, labels, complete discrete settlement and decision independently."""
import json
import numpy as np
import pandas as pd
from e27_solve import ROOT as E24
from e33_plan import selected
from e36_data import archive, banks, GOALS, E33, REF, MODES, same, OUT, DAYS
from e36_plan import choose, release, TASKS

errors = []


def close(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    np.testing.assert_allclose(x, y, atol=1e-9, rtol=0, equal_nan=False)
    errors.append(float(abs(x - y).max()))


def masking(initial, final, day):
    clean = archive("masked")
    models = banks()
    for reverse in (False, True):
        goals = GOALS[:, ::-1] if reverse else GOALS
        pre = choose(clean["n"], clean["ref"], day, models, goals)
        for task in TASKS:
            expected = initial[task]
            same(pre[task], expected[..., ::-1] if reverse else expected)
        for mode in MODES:
            post = release(
                clean["n"], clean["ref"], day, models, pre, clean[mode], goals
            )
            for task in TASKS:
                expected = final[mode + task]
                same(post[task], expected[..., ::-1] if reverse else expected)


def rebuild():
    # Recover both times directly from the original native path records.
    t, _, sub = selected()
    raw = np.empty((147, 3, 27, 2, 2))
    shift = np.empty((147, 3, 2, 2))
    for d, g in sub.groupby("day"):
        rows = pd.read_pickle(E33 / f"paths{d}.pkl")
        pf = pd.read_pickle(E24 / f"paths{d}.pkl")
        facts = pf[pf.kind == "PF"].set_index(["origin", "seed"], verify_integrity=True)
        for origin, r in g.iterrows():
            i = sub.index.get_loc(origin)
            for j, s in enumerate((17, 29, 43)):
                paths = rows[(rows.origin == origin) & (rows.seed == s)].sort_values(
                    "leaf"
                )
                same(paths.leaf, np.arange(27))
                native = np.stack(paths.path)
                raw[i, j] = r.sign * np.degrees(
                    native[:, [1, 9]][:, :, [4, 0]].astype(float)
                )
                fact = facts.at[(origin, s), "path"][[1, 9]][:, [4, 0]].astype(float)
                truth = t[r.idx, [7, 15]][:, [4, 0]].astype(float)
                shift[i, j] = r.sign * (np.degrees(truth) - np.degrees(fact))
    return {"raw": raw, "offset": raw + shift[:, :, None]}, sub.day.to_numpy()


def audit_mode(mode, paths, initial, final, days):
    score = archive("score_" + mode)
    prefix = paths[:, :, [0, 18], 0]
    close(prefix, archive("visible")[mode])
    h = prefix[:, :, [0, 0, 1], 0]
    yaw, roll = paths[:, :, :, 1].transpose(3, 0, 1, 2)
    i, s, m = np.indices((147, 3, 21))
    daily = pd.read_csv(OUT / "daily.csv").query("scoring==@mode").set_index("day")
    deleted = (
        pd.read_csv(OUT / "deletions.csv").query("scoring==@mode").set_index("removed")
    )
    summary = pd.read_csv(OUT / "summary.csv").query("scoring==@mode").iloc[0]
    intervals = (
        pd.read_csv(OUT / "intervals.csv").query("scoring==@mode").set_index("day")
    )

    def avg(v):
        return np.mean([v[days == d].mean() for d in DAYS])

    old = pd.read_csv(REF / "summary.csv").query("gap==8 and scoring==@mode").iloc[0]
    pair = (
        pd.read_csv(REF / "planners.csv")
        .query("scoring==@mode and planner=='Pair'")
        .iloc[0]
    )
    close(
        [summary.A_F, summary.A_U, summary.A_B, summary.A_G, summary.A_min_G],
        [old.F, old.U, old.B, old.G, old.min_deleted],
    )
    close(
        [summary.A_Q, summary.A0_H, summary.A0_shallow, summary.A0_deep],
        [pair.Q, pair.P_hit, pair.shallow, pair.deep],
    )
    flags = {}
    for task in TASKS:
        # Count all hits within each nine-leaf block separately.
        y = np.zeros((147, 3, 21, 3), bool)
        for a in range(3):
            sl = slice(9 * a, 9 * a + 9)
            values = yaw[:, :, sl] - (h[:, :, a, None] if task == "R" else 0.0)
            ok = abs(roll[:, :, sl]) <= 10
            both = []
            for target in GOALS.T:
                both.append(
                    ((abs(values[..., None] - target) <= 2) & ok[..., None]).any(2)
                )
            y[..., a] = both[0] & both[1]
        same(y, score[task + "_Y"])
        flags[task] = y.any(3)
        close(avg(flags[task]), intervals.at[0, task + "_F"])
        for j, action in enumerate(
            (
                np.broadcast_to(initial[task][:, None], (147, 3, 21, 2)),
                final[mode + task],
            )
        ):
            a = action[..., 0] // 9
            same(a, action[..., 1] // 9)
            q = y[i, s, m, a]
            same(q, score[task + "_Q"])
            hit = []
            for b in range(2):
                k = action[..., b]
                value = yaw[i, s, k]
                if task == "R":
                    value = value - h[i, s, a]
                hit.append((abs(value - GOALS[m, b]) <= 2) & (abs(roll[i, s, k]) <= 10))
            result = hit[0] & hit[1]
            same(result, score[f"{task}{j}_H"])
            assert (result <= q).all() and (q <= flags[task]).all()
            close(
                [avg(result), avg(q)], [summary[f"{task}{j}_H"], summary[task + "_Q"]]
            )
        for drop in (0, *DAYS):
            w = np.array([0 if d == drop else 1 / sum(days == d) for d in days])
            w /= w.sum()
            votes = y.sum(1) / 3
            B = sum(max(w @ votes[:, c, a] for a in range(3)) for c in range(21)) / 21
            U = w @ votes.max(2).mean(1)
            row = deleted.loc[drop] if drop else summary
            close([U, B, U - B], [row[task + "_" + key] for key in ("U", "B", "G")])
    delta = flags["R"].astype(float) - flags["A"]
    dx = np.array([delta[days == d].mean() for d in DAYS])
    leave = np.array([np.delete(dx, j).mean() for j in range(7)])
    close(dx, daily.delta_F)
    close(leave, deleted.delta_F)
    close(dx.mean(), summary.delta_F)
    close(
        intervals.range_gain + intervals.union_change + intervals.grid_change,
        intervals.R_F - intervals.A_F,
    )
    return dx, leave


def main():
    initial = archive("initial")
    final = archive("feedback")
    with np.load(E33 / "plans.npz") as old:
        same(initial["origin"], old["origin"])
        same(initial["A"], old["pairs"][:, 0])
    sources, days = rebuild()
    masking(initial, final, days)
    (x, leave), (y, _) = [
        audit_mode(m, sources[m], initial, final, days) for m in MODES
    ]
    rule = json.loads((OUT / "decision.json").read_text())
    assert x.mean() < -1e-9 and y.mean() < -1e-9
    assert x.mean() < 1 / 21 and sum(x > 0) < 5 and leave.min() < 0
    assert not rule["passed"] and rule["route"] == "completion_window"
    close(
        [x.mean(), y.mean(), sum(x > 0), leave.min()],
        [
            rule["delta_offset"],
            rule["delta_raw"],
            rule["positive_days"],
            rule["minimum_deleted"],
        ],
    )
    result = dict(
        cells=4 * 147 * 3 * 21,
        initial_pairs=2 * 147 * 21,
        feedback_pairs=4 * 147 * 3 * 21,
        masked_future=True,
        swapped_labels=True,
        R1_prior_equals_R0=True,
        E33_Pair=True,
        native_prefix_max_abs=float(archive("forecast")["prefix_error"]),
        discrete_mismatches=0,
        max_abs_error=max(errors),
        atol=1e-9,
        route=rule["route"],
    )
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
