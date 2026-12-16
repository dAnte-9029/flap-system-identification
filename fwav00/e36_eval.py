"""Settle after both locks. Each task has its own common-prefix test."""
import json
import numpy as np
import pandas as pd
from e33_eval import geometry, opportunity
from e36_data import MODES, DAYS, GOALS, OUT, archive, outcomes, lock, same
from e36_plan import TASKS

EPS = 1e-9


def events(end, h, start, later):
    scores = {}
    shifts = np.repeat(h[..., [0, 0, 1]], 9, axis=-1)
    for task in TASKS:
        z = end.copy()
        if task == "R":
            z[..., 0] -= shifts
        hit, Y, g = geometry(z, 8)
        if task == "A":
            centered = (z[..., 0] - shifts)[:, :, None, None, :]
            targets = GOALS[..., None] - shifts[:, :, None, None, :]
            same(
                hit,
                (abs(centered - targets) <= 2) & (abs(z[:, :, None, None, :, 1]) <= 10),
            )
        F = g["F"]
        scores[task + "_F"] = F
        scores[task + "_Y"] = Y
        planned = np.broadcast_to(start[task][:, None], later[task].shape)
        same(planned // 9, later[task] // 9)
        for j, pair in enumerate((planned, later[task])):
            same(pair[..., 0] // 9, pair[..., 1] // 9)
            Q = np.take_along_axis(Y, pair[..., :1] // 9, -1)[..., 0]
            paid = np.take_along_axis(hit, pair[..., None], -1)[..., 0]
            H = paid.all(-1)
            assert (H <= Q).all() and (Q <= F).all()
            if j:
                same(Q, scores[task + "_Q"])
            scores[task + "_Q"] = Q
            for key, v in zip(
                ("H", "shallow", "deep", "remaining"),
                (H, paid[..., 0], paid[..., 1], Q & ~H),
            ):
                scores[f"{task}{j}_{key}"] = v
    scores["gain"] = ~scores["A_F"] & scores["R_F"]
    scores["loss"] = scores["A_F"] & ~scores["R_F"]
    return scores


def reduce(scores, day, group):
    r = {
        k: np.mean([v[day == d].mean() for d in group])
        for k, v in scores.items()
        if v.ndim == 3
    }
    for task in TASKS:
        values = opportunity(scores[task + "_Y"].mean(1), day, group)
        assert (
            0 <= values["B"] <= values["U"] + EPS
            and values["U"] <= r[task + "_F"] + EPS
        )
        r.update({task + "_" + k: v for k, v in values.items()})
        r[task + "_feedback"] = r[task + "1_H"] - r[task + "0_H"]
    r["delta_F"] = r["R_F"] - r["A_F"]
    r["delta_H0"] = r["R0_H"] - r["A0_H"]
    assert abs(r["gain"] - r["loss"] - r["delta_F"]) < EPS
    return r


def decision(s, daily, deleted):
    off, raw = s
    x, y = off["delta_F"], raw["delta_F"]
    good = sum(r["delta_F"] > 0 for r in daily if r["scoring"] == "offset")
    minimum = min(r["delta_F"] for r in deleted if r["scoring"] == "offset")
    passed = x >= 1 / 21 and good >= 5 and minimum > 0 and y > 0
    ref = None
    if min(x, y) < -EPS and max(x, y) > EPS:
        route = "offset_dependence"
    elif not passed:
        route = "completion_window"
    elif any(r["R_G"] < 0.05 or r["R_min_G"] < 0.03 for r in s):
        route = "prefix_tradeoff"
    elif any(r["R_Q"] <= r["R_B"] for r in s):
        route = "initial_information"
    else:
        route = "independent_comparison"
        improved = sum(r["R_feedback"] > 0 for r in daily if r["scoring"] == "offset")
        ref = "R1" if improved >= 5 and min(r["R_feedback"] for r in s) > 0 else "R0"
    return dict(
        delta_offset=x,
        threshold=1 / 21,
        positive_days=int(good),
        minimum_deleted=minimum,
        delta_raw=y,
        passed=bool(passed),
        route=route,
        reference=ref,
    )


def main():
    start = archive("initial")
    later = archive("feedback")
    data = archive("forecast")
    visible = archive("visible")
    day = data["day"]
    same(start["origin"], later["origin"])
    ends = outcomes()
    summary, daily, deleted, policies = [], [], [], []
    for mode in MODES:
        h = visible[mode][..., 0]
        score = events(ends[mode], h, start, {k: later[mode + k] for k in TASKS})
        lock("score_" + mode, **score)
        r = reduce(score, day, DAYS)
        for d in DAYS:
            daily.append(
                dict(
                    scoring=mode, day=d, n=int(sum(day == d)), **reduce(score, day, [d])
                )
            )
            v = reduce(score, day, [e for e in DAYS if e != d])
            deleted.append(
                dict(
                    scoring=mode,
                    removed=d,
                    **{
                        k: v[k]
                        for k in [
                            "A_F",
                            "R_F",
                            "delta_F",
                            "A_U",
                            "A_B",
                            "A_G",
                            "R_U",
                            "R_B",
                            "R_G",
                        ]
                    },
                )
            )
        for task in TASKS:
            r[task + "_min_G"] = min(
                q[task + "_G"] for q in deleted if q["scoring"] == mode
            )
            for j in ("0", "1"):
                policy = task + j
                policies.append(
                    dict(
                        scoring=mode,
                        policy=policy,
                        F=r[task + "_F"],
                        Q=r[task + "_Q"],
                        **{
                            k: r[policy + "_" + k]
                            for k in ["H", "shallow", "deep", "remaining"]
                        },
                    )
                )
        summary.append(dict(scoring=mode, **r))
    result = decision(summary, daily, deleted)
    (OUT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    for key, rows in [
        ("summary", summary),
        ("policies", policies),
        ("daily", daily),
        ("deletions", deleted),
    ]:
        pd.DataFrame(rows).to_csv(OUT / (key + ".csv"), index=False)
    print(result)


if __name__ == "__main__":
    main()
