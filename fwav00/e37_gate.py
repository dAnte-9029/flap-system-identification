"""Freeze extrapolation qualification and common support before any target test."""
import json
import numpy as np
import pandas as pd
from e27_solve import directed
from e37_data import DAYS, OUT, read, lock, same

NAMES = ("N", "P17", "P29", "P43", "P")


def errors(pred, truth):
    delta = truth[:, 10:] - truth[:, 9:10]
    err = pred[:, :, 10:] - pred[:, :, 9:10] - delta[:, None]
    terminal = pred[:, :, 14] - truth[:, None, 14]
    zero = np.broadcast_to(-delta[:, None], err.shape)

    def loss(v):
        return ((v / [2.0, 10.0]) ** 2).sum(-1).mean(-1)

    return dict(
        zero=loss(zero),
        loss=loss(err),
        gain=loss(zero) - loss(err),
        yaw=(err[..., 0] ** 2).mean(2),
        roll=(err[..., 1] ** 2).mean(2),
        zero_yaw=(zero[..., 0] ** 2).mean(2),
        zero_roll=(zero[..., 1] ** 2).mean(2),
        end_yaw=terminal[..., 0] ** 2,
        end_roll=terminal[..., 1] ** 2,
        bias_yaw=terminal[..., 0],
        bias_roll=terminal[..., 1],
    )


def main():
    a = read("data")
    eligible = np.zeros(len(a["origin"]), bool)
    coverage = []
    losses = []
    by_day = []
    for d in DAYS:
        day = a["day"] == d
        fact, cal, cand = [read(f"{name}{d}") for name in ("facts", "cal", "paths")]
        rows = fact["rows"]
        same(rows, np.flatnonzero(day & a["full"]))
        same(cal["rows"], np.flatnonzero(~day & a["full"]))
        subset = cand["rows"]
        same(subset, np.flatnonzero(day & a["full"] & a["S"]))
        valid = fact["valid"].all(1)[a["S"][rows]]
        step = cand["step"]
        first = np.where(step < 0, 15, step).min((1, 2))
        eligible[subset] = valid & (first == 15)
        for j in range(15):
            losses.append(
                dict(
                    day=d,
                    action_index=j,
                    first_lost_starts=int(((first == j) & valid).sum()),
                    **{
                        reason: int(((step == j) & (cand["reason"] == reason)).sum())
                        for reason in ("support", "invalid", "bounds")
                    },
                )
            )
        idx = day & eligible
        coverage.append(
            dict(
                day=d,
                candidates=int(day.sum()),
                complete=len(rows),
                missing=int(day.sum() - len(rows)),
                S27=int((day & a["S"]).sum()),
                S27_missing=int((day & a["S"] & ~a["full"]).sum()),
                replayed=len(subset),
                fact_lost=int((~valid).sum()),
                path_lost=int((valid & (first < 15)).sum()),
                S15=int(idx.sum()),
                flights=len(set(a["fid"][idx])),
                cal=len(cal["rows"]),
                cal_failed=int((~cal["valid"]).sum()),
                **{
                    name + "_error": float(obj["max_error"])
                    for name, obj in zip(("fact", "cal", "plan"), (fact, cal, cand))
                },
            )
        )
        sign = a["sign"][rows, None, None]
        pred = directed(fact["paths"], sign[:, None])
        truth = directed(a["t"][rows, 6:, :5], sign)
        metrics = errors(pred, truth)
        for j, name in enumerate(NAMES):
            select = [j] if j < 4 else [1, 2, 3]
            failed = int((~fact["valid"][:, select]).sum())
            by_day.append(
                dict(
                    day=d,
                    model=name,
                    n=len(rows),
                    failed=failed,
                    **{k: float(v[:, select].mean()) for k, v in metrics.items()},
                )
            )
    frame = pd.DataFrame(by_day)
    passes = {}
    for name, g in frame.groupby("model"):
        best = g.gain.idxmax()
        gains = g.gain
        row = dict(
            day=0,
            model=name,
            n=g.n.sum(),
            failed=g.failed.sum(),
            positive=(gains > 0).sum(),
            best_day=g.at[best, "day"],
            without_best=gains.drop(best).mean(),
            **g[list(metrics)].mean().to_dict(),
        )
        by_day.append(row)
        passes[name] = bool(
            row["failed"] == 0
            and row["gain"] > 0
            and row["positive"] >= 5
            and row["without_best"] > 0
        )
    df = pd.DataFrame(by_day)
    for k in ("yaw", "roll", "zero_yaw", "zero_roll", "end_yaw", "end_roll"):
        df[k + "_rmse_deg"] = np.sqrt(df.pop(k))
    df.to_csv(OUT / "extrapolation.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "coverage.csv", index=False)
    pd.DataFrame(losses).to_csv(OUT / "losses.csv", index=False)
    n = int(eligible.sum())
    flights = len(set(a["fid"][eligible]))
    days = sum(r["S15"] > 0 for r in coverage)
    enough = sum(r["S15"] >= 3 and r["flights"] >= 2 for r in coverage)
    covered = n >= 100 and flights >= 20 and days >= 6 and enough >= 5
    assert not any(r["cal_failed"] for r in coverage), "invalid calibration path"
    gate = dict(
        starts=n,
        flights=flights,
        days=days,
        qualified_days=enough,
        coverage=covered,
        N=passes["N"],
        P=passes["P"],
        formal=covered and passes["N"] and passes["P"],
    )
    lock("support", origin=a["origin"], keep=eligible, formal=gate["formal"])
    (OUT / "gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(gate)
    print(df[df.day == 0].to_string(index=False))


if __name__ == "__main__":
    main()
