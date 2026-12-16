"""Stage 2. Apply one immutable daily coupling to both frozen outcomes."""
import numpy as np
import pandas as pd
from e34_lock import LOCK, BASE, DAYS, M, LOCAL, OUT, same
from e33_eval import geometry, settle
from e33_plan import read

MODES = ("offset", "raw")
CAUSES = ("span", "gap", "roll", "range", "integer", "mismatch", "early", "common")


def inputs():
    frozen = read(LOCK)
    same(frozen["centers"], M)
    for d in DAYS:
        mask = frozen["day"] == d
        w = frozen["wN"][mask]
        assert (w > 0).all()
        assert abs(w.sum(1) - 1 / len(w)).max() <= 1e-12
        assert abs(w.sum(0) - 1 / 21).max() <= 1e-12
        same(frozen["w0"][mask], np.full_like(w, 1 / (21 * len(w))))
    plans = read(BASE / "plans.npz")
    ends = read(BASE / "ends.npz")
    for data in (plans, ends):
        same(data["origin"], frozen["origin"])
    raw = ends["raw"]
    assert raw.shape == (147, 3, 27, 2) and ends["shift"].shape == (147, 3, 2)
    return frozen, plans, dict(offset=raw + ends["shift"][:, :, None], raw=raw)


def classify(end, A, F):
    # Test each ordered pair separately before union. Continuous intersections
    # are used only for diagnosing the range and integer grid restrictions.
    k, l = np.indices((27, 27)).reshape(2, -1)
    yaw = end[..., 0]
    good = abs(end[..., 1]) <= 10
    x, y = yaw[..., k], yaw[..., l]
    lo = np.maximum(x + 2, y - 6)
    hi = np.minimum(x + 6, y - 2)
    possible = (y - x >= 4) & (y - x <= 12)
    level = possible & good[..., k] & good[..., l]
    intersects = level & (lo <= 25) & (hi >= 5)
    grid = np.stack([((lo <= m) & (hi >= m) & level).any(-1) for m in M], -1)
    same(grid, A)
    none = np.select(
        [
            np.ptp(yaw, axis=-1) < 4,
            ~possible.any(-1),
            ~level.any(-1),
            ~intersects.any(-1),
            ~grid.any(-1),
        ],
        range(5),
        default=5,
    )
    codes = np.where(F, 7, np.where(A, 6, none[..., None]))
    same(codes < 6, ~A)
    same((codes < 5).all(2), ~A.any(2))
    relaxed = np.stack(
        [
            ((abs(yaw - (m - 4)) <= 2).any(-1) & (abs(yaw - (m + 4)) <= 2).any(-1))
            for m in M
        ],
        -1,
    )
    return codes, relaxed & ~A


def measures(w, f, y, nd):
    F = (w * f).sum() / nd
    U = (w * y.max(2)).sum() / nd
    B = (w[..., None] * y).sum(0).max(1).sum() / nd
    assert 0 <= B <= U + 1e-12 and U <= F + 1e-12
    return dict(F=F, U=U, B=B, G=U - B)


def evaluate(name, w, day, scenarios):
    summary, daily, deletions, conditions = [], [], [], []
    for mode, (f, y, base) in scenarios.items():
        rec = measures(w, f, y, 7)
        for d in DAYS:
            i = day == d
            daily.append(
                dict(weight=name, scoring=mode, day=d, **measures(w[i], f[i], y[i], 1))
            )
            sub = measures(w[~i], f[~i], y[~i], 6)
            deletions.append(dict(weight=name, scoring=mode, removed=d, **sub))
        change = rec["F"] - base
        values = [("delta_F", change, 1 / 21), ("G", rec["G"], 0.05)]
        values.extend(
            (f"G_without_{r['removed']}", r["G"], 0.03)
            for r in deletions
            if r["scoring"] == mode
        )
        conditions.extend(
            dict(weight=name, scoring=mode, test=k, value=v, threshold=t, margin=v - t)
            for k, v, t in values
        )
        summary.append(
            dict(
                weight=name,
                scoring=mode,
                **rec,
                delta_F=change,
                min_deleted=min(v for _, v, _ in values[2:]),
            )
        )
    return [summary, daily, deletions, conditions]


def save(tables):
    for name, table in zip(["summary", "daily", "deletions", "conditions"], tables):
        pd.DataFrame(table).to_csv(OUT / (name + ".csv"), index=False)


def average(w, value):
    if value.ndim == 3:
        value = value.mean(1)
    return (w * value).sum() / 7


def main():
    frozen, plans, ends = inputs()
    OUT.mkdir(exist_ok=True)
    day = frozen["day"]
    w0 = frozen["w0"]
    scenarios = {}
    reasons, planners, baseline = [], [], []
    execution = {}
    for mode, end in ends.items():
        hit, Y, g = geometry(end, 8)
        metrics, diff, actual = settle(hit, Y, plans)
        old = read(BASE / (mode + ".npz"))
        for k, v in dict(**g, Y=Y, **actual).items():
            same(v, old[k])
        codes, rescue = classify(end, g["A"], g["F"])
        rec = {k: average(w0, codes == j) for j, k in enumerate(CAUSES)}
        assert abs(sum(rec.values()) - 1) < 1e-12
        assert abs(sum(list(rec.values())[:6]) + average(w0, g["A"]) - 1) < 1e-12
        reasons.append(
            dict(
                scoring=mode,
                **rec,
                no_center=average(w0, codes < 5),
                no_center_count=(~g["A"].any(2)).sum(),
                roll_rescue=average(w0, rescue),
            )
        )
        scenarios[mode] = (g["F"].mean(1), Y.mean(1), average(w0, g["F"]))
        execution[mode] = metrics
        baseline.append(
            dict(
                scoring=mode,
                gap=8,
                cells=g["A"].size,
                **{k: average(w0, v) for k, v in g.items()},
                disagree=average(w0, diff),
            )
        )
        np.savez(LOCAL / (mode + ".npz"), Y=Y, F=g["F"], codes=codes, rescue=rescue)
    tables = [[], [], [], []]
    for name in ("w0", "wN"):
        w = frozen[name]
        result = evaluate(name, w, day, scenarios)
        for table, rows in zip(tables, result):
            table.extend(rows)
        for index, r in enumerate(result[0]):
            mode = r["scoring"]
            for planner, values in execution[mode].items():
                p = {k: average(w, v) for k, v in values.items()}
                planners.append(
                    dict(
                        weight=name,
                        scoring=mode,
                        planner=planner,
                        **p,
                        Q_minus_B=p["Q"] - r["B"],
                        hit_over_F=p["P_hit"] / r["F"] if r["F"] else np.nan,
                        seed_gap=r["F"] - r["U"],
                        prefix_loss=r["U"] - p["Q"],
                        suffix_loss=p["Q"] - p["P_hit"],
                    )
                )
            if name == "w0":
                baseline[index].update(
                    r,
                    seed_gap=r["F"] - r["U"],
                    hit_delta=planners[-2]["P_hit"] - planners[-1]["P_hit"],
                )
    save(tables)
    for key, rows in [
        ("geometry", reasons),
        ("planners", planners),
        ("baseline", baseline),
    ]:
        pd.DataFrame(rows).to_csv(OUT / (key + ".csv"), index=False)
    print(pd.DataFrame(tables[0]).to_string(index=False))
    print(pd.DataFrame(reasons).to_string(index=False))


if __name__ == "__main__":
    main()
