"""Independent E22 checks via difference of squares on E21 terminal values."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from e21_run import load

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "diagnostics_e22"
EPS = 1e-9


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=EPS, rtol=EPS, equal_nan=False)
    return float(np.max(abs(np.asarray(actual) - np.asarray(expected))))


def algebra(y, bg, bn, rg, rn):
    fg, fn = bg + rg, bn + rn
    db, dr = bn - bg, rn - rg
    z = 2 * y - fg - fn
    k, d = db * z, dr * z
    return dict(
        GG=(y - fg) ** 2,
        GN=(y - fg - dr) ** 2,
        NG=(y - fn + dr) ** 2,
        NN=(y - fn) ** 2,
        T=k + d,
        H=k - d,
        K=k,
        D=d,
        K_G=k + db * dr,
        K_N=k - db * dr,
        D_G=d + db * dr,
        D_N=d - db * dr,
    )


def direction(values):
    def stable(v):
        best = next(i for i, n in enumerate(v) if max(v) - n <= EPS)
        rest = np.delete(v, best)
        return int(sum(v) > 7 * EPS and sum(v > EPS) >= 6 and sum(rest) > 6 * EPS)

    return stable(values) - stable(-values)


def main():
    for args, expected in [((4, 8, 1, 1), [24, 24, 24, 0]), ((1, 1, 4, 8), [24, 0, -24, 24])]:
        test = algebra(10, *args)
        assert [test[k] for k in ["T", "K", "H", "D"]] == expected
    df, tape, events = load("data")
    support = load("support")
    ref = pd.read_csv(ROOT / "diagnostics_e21/facts.csv", float_precision="round_trip")
    ref = ref[ref["sample"] == "mid"].set_index(["day", "kind"])
    saved = pd.read_parquet("/home/zn/fwav00-e22/losses.parquet")
    daily = pd.read_csv(OUT / "daily_mse.csv").set_index(["cohort", "base", "day"])
    gains = pd.read_csv(OUT / "gains.csv").set_index(["cohort", "base", "metric"])
    counts = pd.read_csv(OUT / "matches.csv").set_index(["cohort", "mode", "day"])
    assert (len(saved), len(daily), len(gains), len(counts)) == (828, 28, 32, 42)
    totals, yaw_errors, rows = [], [], []
    for day in [6, 11, 12, 13, 15, 16, 18]:
        f, sim = load(f"facts{day}"), load(f"sims{day}")
        ids = sorted(sim)
        assert ids == sorted(events.index[(events.day == day) & events.mid])
        ix = events.loc[ids, "idx"].to_numpy()
        sign = np.sign(tape[ix, 5, 5])
        np.testing.assert_array_equal(sign, events.loc[ids, "sign"])
        for col in ["day", "fid", "mode"]:
            np.testing.assert_array_equal(df.iloc[ix][col], support.loc[ids, col])
        y = np.degrees(tape[ix, -1, 4]) * sign

        def terminal(key):
            return sign * np.degrees(
                [f[i, key][0][9, 4] if key[1] in "FC" else sim[i][1][key][0][9, 4] for i in ids]
            )

        fg, fn, cg, cn = map(terminal, ["GF", "NF", "GC", "NC"])
        mse = []
        for name, pred in zip(["GF", "NF", "GC", "NC"], [fg, fn, cg, cn]):
            mse.append(np.mean((y - pred) ** 2))
            assert ref.loc[(day, name), "n"] == len(ids)
            yaw_errors.append(check(np.sqrt(mse[-1]), ref.loc[(day, name), "yaw2"]))
        totals.append([mse[0] - mse[1], mse[2] - mse[3]])
        match = np.array(
            [
                [
                    all(abs(sim[i][0][a, j, 0] - tape[k, j + 5, 5]) <= np.deg2rad(4) for j in range(n))
                    for a in range(2)
                    for n in (3, 5, 10)
                ]
                for i, k in zip(ids, ix)
            ]
        )
        for cohort, mask in [("S", support.loc[ids, "S"].values), ("mid", np.ones(len(ids), bool))]:
            for mode in [0, 3, 15]:
                keep = mask & ((df.iloc[ix]["mode"].values == mode) | (mode == 0))
                np.testing.assert_array_equal(
                    counts.loc[(cohort, mode, day)].values, np.r_[match[keep].sum(0), keep.sum()]
                )
        for base in ["AB", "C"]:
            bg, bn = (
                ((terminal(m + "A") + terminal(m + "B")) * 0.5 for m in "GN")
                if base == "AB"
                else (cg, cn)
            )
            values = algebra(y, bg, bn, fg - bg, fn - bn)
            for j, i in enumerate(ids):
                rows.append(
                    dict(
                        origin=i,
                        base=base,
                        day=day,
                        S=support.at[i, "S"],
                        **{k: v[j] for k, v in values.items()},
                    )
                )
    rebuilt = pd.DataFrame(rows).set_index(["base", "origin"]).sort_index()
    expected = saved.sort_index()
    assert rebuilt.index.equals(expected.index)
    error = check(rebuilt[expected.columns], expected)
    directions, means = {}, {}
    for cohort in ["S", "mid"]:
        sub = rebuilt[rebuilt.S] if cohort == "S" else rebuilt
        for base in ["AB", "C"]:
            g = sub.loc[base].groupby("day")
            d = g[list(expected.columns)].mean()
            old = daily.loc[(cohort, base), :].sort_index()
            np.testing.assert_array_equal(g.size(), old.n)
            check(d, old[d.columns])
            for key in ["T", "H", "K", "D", "K_G", "K_N", "D_G", "D_N"]:
                v = d[key].values
                result = gains.loc[(cohort, base, key)]
                best, worst = [
                    next(i for i, t in enumerate(v) if abs(t - b) <= EPS) for b in [max(v), min(v)]
                ]
                check(
                    [v.mean(), np.delete(v, best).mean(), np.delete(v, worst).mean()],
                    [result["mean"], result.without_best, result.without_worst],
                )
                assert (
                    sum(v > EPS),
                    sum(abs(v) <= EPS),
                    sum(v < -EPS),
                    d.index[best],
                    d.index[worst],
                    direction(v),
                ) == (
                    result.positive,
                    result.tie,
                    result.negative,
                    result.best,
                    result.worst,
                    result.direction,
                )
                if cohort == "S":
                    directions[base, key] = direction(v)
                    means[base, key] = v.mean()
    all_counts = counts.groupby(level=[0, 1]).sum()
    np.testing.assert_array_equal(
        all_counts.loc[("mid", 0), ["A3", "A5", "A10", "B3", "B5", "B10", "n"]],
        [11, 5, 2, 251, 9, 3, 414],
    )
    np.testing.assert_array_equal(all_counts.loc[("mid", 3), ["A10", "B10", "n"]], [0, 0, 247])
    h = directions["AB", "H"]
    win = "K" if h > 0 else "D"
    paired = min(means[b, win + "_" + m] for b in ("AB", "C") for m in "GN")
    if directions["AB", "T"] != 1:
        route = 1
    elif not h:
        route = 2
    elif h != directions["C", "H"] or paired <= EPS:
        route = 3
    else:
        route = 4 if h > 0 else 5
    t, c = np.mean(totals, axis=0)
    assert (round(t, 6), round(c, 6)) == (73.773772, 75.939583)
    audit = dict(
        route=route,
        events=len(support),
        supported=int(support.S.sum()),
        sign_tests=2,
        yaw2_rows=len(yaw_errors),
        max_yaw2_diff=max(yaw_errors),
        max_event_diff=error,
        daily_rows=len(daily),
        gain_rows=len(gains),
        match_rows=len(counts),
        mid_T=t,
        mid_C_gap=c,
        H_AB=means["AB", "H"],
        H_C=means["C", "H"],
        minimum_winning_pair_mean=paired,
    )
    print(audit)
    (OUT / "verification.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
