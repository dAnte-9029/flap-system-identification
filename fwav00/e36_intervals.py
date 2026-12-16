"""Independent ordered-pair reconstruction, preserving points and holes."""
import numpy as np
import pandas as pd
from e36_data import archive, outcomes, MODES, OUT, DAYS, same


def union(intervals):
    merged = []
    for a, b in sorted(intervals):
        if not merged or a > merged[-1][1]:
            merged.append((a, b))
        else:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
    return merged


def length(intervals, lo=-np.inf, hi=np.inf):
    return sum(max(0.0, min(b, hi) - max(a, lo)) for a, b in intervals)


def grid(intervals):
    return [any(a <= m <= b for a, b in intervals) for m in range(5, 26)]


def metrics(intervals):
    W = length(intervals) / 20
    L = length(intervals, 5, 25) / 20
    low = length(intervals, hi=5) / 20
    high = length(intervals, lo=25) / 20
    F = sum(grid(intervals)) / 21
    outside = bool(intervals) and not any(b >= 5 and a <= 25 for a, b in intervals)
    assert abs(W - L - low - high) < 1e-12
    return dict(W=W, L=L, O=W - L, low=low, high=high, E=F - L, F=F, outside=outside)


def compare(end, h, score):
    rows = []
    err = 0.0
    for i, s in np.ndindex(end.shape[:2]):
        A, R = [], []
        for a in range(3):
            leaves = end[i, s, a * 9 : a * 9 + 9]
            yaw = leaves[abs(leaves[:, 1]) <= 10, 0]
            pairs = []
            for x in yaw:
                for y in yaw:
                    lo, hi = max(x + 2, y - 6), min(x + 6, y - 2)
                    if lo <= hi:
                        pairs.append((lo, hi))
            before = union(pairs)
            shift = h[i, s, int(a == 2)]
            after = [(l - shift, r - shift) for l, r in before]
            err = max(err, abs(length(before) - length(after)))
            same(grid(before), score["A_Y"][i, s, :, a])
            same(grid(after), score["R_Y"][i, s, :, a])
            A.extend(before)
            R.extend(after)
            if a == 1:
                err = max(err, abs(length(union(A)) - length(union(R))))
        row = {}
        for task, intervals in [("A", union(A)), ("R", union(R))]:
            same(grid(intervals), score[task + "_F"][i, s])
            row.update({task + "_" + k: v for k, v in metrics(intervals).items()})
        row.update(
            origin_row=i,
            seed_row=s,
            into_range=row["A_outside"] and not row["R_outside"],
            out_of_range=row["R_outside"] and not row["A_outside"],
            range_gain=row["A_O"] - row["R_O"],
            union_change=row["R_W"] - row["A_W"],
            grid_change=row["R_E"] - row["A_E"],
            continuous_gain=row["R_L"] - row["A_L"],
        )
        delta = row["R_F"] - row["A_F"]
        err = max(
            err,
            abs(delta - row["range_gain"] - row["union_change"] - row["grid_change"]),
        )
        rows.append(row)
    assert err <= 1e-9
    return pd.DataFrame(rows), err


def main():
    day = archive("forecast")["day"]
    visible = archive("visible")
    ends = outcomes()
    all_rows = []
    for mode in MODES:
        rows, err = compare(ends[mode], visible[mode][..., 0], archive("score_" + mode))
        rows["day"] = day[rows.pop("origin_row")]
        rows.pop("seed_row")
        daily = rows.groupby("day").mean()
        same(daily.index, DAYS)
        for d in [0, *DAYS]:
            part = rows if not d else rows[rows.day == d]
            v = daily.mean() if not d else daily.loc[d]
            counts = {
                k + "_count": int(part[k].sum())
                for k in ["A_outside", "R_outside", "into_range", "out_of_range"]
            }
            all_rows.append(dict(scoring=mode, day=d, **v, **counts))
        print(mode, "maximum length/identity error", err)
    pd.DataFrame(all_rows).to_csv(OUT / "intervals.csv", index=False)


if __name__ == "__main__":
    main()
