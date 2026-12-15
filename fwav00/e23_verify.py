"""Independent E22 four-loss reconstruction, without the E23 scoring functions."""
from itertools import combinations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from e21_run import load
from e23_paths import LOCAL, read

OUT = Path(__file__).resolve().parent / "diagnostics_e23"
EPS = 1e-9


def check(a, b, tol=EPS):
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol, equal_nan=False)
    return float(np.max(abs(np.asarray(a) - np.asarray(b))))


def crossed(x, f, y):
    gg, gn, ng, nn = [(y - (x[a] + (f[b] - x[b]))) ** 2 for a in range(2) for b in range(2)]
    value = ((gg - ng) + (gn - nn)) / 2
    error = check(value, (x[1] - x[0]) * (2 * y - sum(f)))
    return value, error


def rebuild(a, b, c, d):
    first = b - a
    second = d - c
    early = c - a
    late = d - b
    return dict(
        U=d - a,
        R0=first,
        R1=second,
        V_M=early,
        V_H=late,
        R=(first + second) / 2,
        V=(early + late) / 2,
        D=b - c,
        I=d + a - b - c,
        D_R=first - late,
        D_V=second - early,
    )


def interactions(a0, b0, h0, a1, b1, h1):
    da, db = a1 - a0, b1 - b0
    return h1 - h0 - (da + db) / 2, db - da


def direction(v):
    def positive(x):
        best = next(j for j, e in enumerate(x) if max(x) - e <= EPS)
        return int(sum(x) > 7 * EPS and sum(x > EPS) >= 6 and sum(np.delete(x, best)) > 6 * EPS)

    return positive(v) - positive(-v)


def main():
    test = rebuild(0, 2, 3, 12)
    assert [test[name] for name in ("U", "I", "D", "D_R", "D_V")] == [12, 7, -1, -8, 6]
    assert interactions(0, 0, 0, -2, 2, 0) == (0, 4)
    df, t, ev = load("data")
    support = load("support")
    angles = pd.read_parquet(LOCAL / "angles.parquet")
    expected = pd.read_parquet(LOCAL / "transfer.parquet")
    rows = []
    prefix_error = roll_error = k_error = 0.0
    added = on_s = 0
    for d in [6, 11, 12, 13, 15, 16, 18]:
        fit = load(f"fit{d}")
        train = df.loc[fit["train"]]
        assert not (train.day.eq(d) | train.fid.eq(26)).any()
        old, ab = load(f"facts{d}"), load(f"sims{d}")
        batch = read(d)
        assert set(batch) == set(ab) == set(ev.index[ev.mid & ev.day.eq(d)])
        for i, (k, mode, cmd, paths, hits) in batch.items():
            assert (k, mode) == (ev.at[i, "idx"], df.at[k, "mode"])
            s = bool(support.at[i, "S"])
            assert s == (hits is not None)
            u = t[k, 5:15, 5:]
            for c in ("A0", "B0", "H0", "A1", "B1", "H1"):
                expected_u = u.copy()
                if c[1] == "0":
                    expected_u[:, 1:] = u[0, 1:]
                stop = {"A": 1, "B": 3, "H": 10}[c[0]]
                expected_u[:, 0] = u[0, 0]
                if stop < 10:
                    expected_u[stop, 0] /= 2
                    expected_u[stop + 1 :, 0] = 0
                np.testing.assert_array_equal(cmd[c], expected_u)
            assert len(cmd) == 6
            six = s
            if s:
                for c in cmd:
                    good = len(hits[c]) > 0
                    for m in "GN":
                        sequence = hits[m + c]
                        assert len(sequence) == 9
                        good &= all(a.size > 0 for a in sequence)
                    if c in ("A0", "B0"):
                        assert good
                    six &= good
            assert six == angles.at[i, "S6"]
            for m in "GN":
                for key, data in [
                    ("A0", ab[i][1][m + "A"]),
                    ("B0", ab[i][1][m + "B"]),
                    ("H1", old[i, m + "C"]),
                    ("F", old[i, m + "F"]),
                ]:
                    np.testing.assert_array_equal(paths[m + key][0], data[0])
                for key in cmd:
                    p, ok, out = paths[m + key]
                    assert (
                        ok
                        and np.isfinite(p).all()
                        and (p[:, 2] > 0).all()
                        and (abs(p[:, :2]) < np.pi / 2).all()
                    )
                    assert (
                        not out
                        and (p[:, :4] >= fit["bounds"][0]).all()
                        and (p[:, :4] <= fit["bounds"][1]).all()
                    )
                    if key in ("A1", "B1", "H0"):
                        added += 1
                        on_s += int(s)
                for a, b in combinations(cmd, 2):
                    n = int(np.logical_and.accumulate((cmd[a] == cmd[b]).all(1)).sum())
                    assert n >= 1
                    prefix_error = max(
                        prefix_error,
                        check(paths[m + a][0][:n], paths[m + b][0][:n], EPS if m == "G" else 1e-5),
                    )
            for plan in "ABH":
                roll_error = max(
                    roll_error, check(paths["G" + plan + "0"][0][:, 0], paths["G" + plan + "1"][0][:, 0])
                )
            sign = np.sign(u[0, 0])
            ends = {c: sign * np.rad2deg([paths[m + c][0][9, 4] for m in "GN"]) for c in [*cmd, "F"]}
            ij = interactions(*(ends[c] for c in ["A0", "B0", "H0", "A1", "B1", "H1"]))
            for name, v in zip("ij", ij):
                check(angles.loc[i, ["G" + name, "N" + name]].to_numpy(float), v)
            f = ends["F"]
            y = sign * np.rad2deg(t[k, 15, 4])
            values = []
            for l in "01":
                for base in [(ends["A" + l] + ends["B" + l]) / 2, ends["H" + l]]:
                    val, err = crossed(base, f, y)
                    k_error = max(k_error, err)
                    values.append(val)
            residual = crossed(f - ends["H1"], f, y)[0]
            rows.append(
                dict(
                    origin=i,
                    day=d,
                    S=s,
                    S6=six,
                    fid=df.at[k, "fid"],
                    total=values[0] + (values[3] - values[0]) + residual,
                    **rebuild(*values),
                )
            )
    assert (added, on_s) == (2484, 942)
    rebuilt = pd.DataFrame(rows).set_index("origin")
    assert set(rebuilt.index) == set(expected.index) == set(support.index)
    event_error = check(rebuilt.loc[expected.index, expected.columns], expected)
    ref = pd.read_csv(OUT.parent / "diagnostics_e22/daily_mse.csv", float_precision="round_trip")
    tables = pd.read_csv(OUT / "daily.csv").set_index(["cohort", "day"])
    stats = pd.read_csv(OUT / "stability.csv").set_index(["cohort", "metric"])
    old_error = 0.0
    daily = {}
    for key, group in [("S", rebuilt[rebuilt.S]), ("mid", rebuilt), ("S6", rebuilt[rebuilt.S6])]:
        g = group.groupby("day")
        b = g[list(expected.columns) + ["total"]].mean()
        daily[key] = b
        tab = tables.loc[key]
        np.testing.assert_array_equal(tab.index, b.index)
        np.testing.assert_array_equal(tab.n, g.size())
        np.testing.assert_array_equal(tab.flights, g.fid.nunique())
        check(b[expected.columns], tab[expected.columns])
        if key != "S6":
            base = ref[ref.cohort == key].set_index(["base", "day"])
            ab, c = base.loc["AB"], base.loc["C"]
            for v in [c.K - ab.K, (c.H - ab.H) / 2]:
                old_error = max(old_error, check(b.U, v))
            for v in [ab, c]:
                np.testing.assert_array_equal(v.n, g.size())
                old_error = max(old_error, check(b.total, v["T"]))
            for col in expected:
                r = stats.loc[key, col]
                assert direction(b[col].values) == r.direction
                check(b[col].mean(), r["mean"])
    s = daily["S"]
    avg = s.mean()
    dr, dv, main_dir = [direction(s[k].values) for k in ("D_R", "D_V", "D")]
    if {dr, dv} == {-1, 1}:
        route = 3
    elif main_dir == 1 and all(avg[k] > EPS for k in ("R0", "R1", "D_R", "D_V")):
        route = 1
    elif main_dir == -1 and max(avg.D_R, avg.D_V) < -EPS and min(avg.V_M, avg.V_H) > EPS:
        route = 2
    else:
        route = 4
    six = rebuilt[rebuilt.S6]
    count = sum(len(z) >= 3 and len(set(z.fid)) >= 2 for _, z in six.groupby("day"))
    aligned = all(np.sign(avg[k]) * daily["S6"][k].mean() > EPS for k in ["D_R", "D_V"])
    enough = len(six) >= 20 and count >= 4
    decision = dict(
        route=route,
        adequate_days=count,
        six_n=len(six),
        coverage=enough,
        aligned=aligned,
        limited=not enough or (route != 4 and not aligned),
    )
    assert decision == json.loads((LOCAL / "decision.json").read_text())
    audit = dict(
        **decision,
        new_paths=added,
        new_on_S=on_s,
        events=len(rows),
        symbol_tests=2,
        prefix_error=prefix_error,
        G_roll_error=roll_error,
        max_K_error=k_error,
        event_error=event_error,
        E22_daily_error=old_error,
        S_U=avg.U,
        mid_U=daily["mid"].U.mean(),
        S_D=avg.D,
        S6_D=daily["S6"].D.mean(),
    )
    print(audit)
    (OUT / "verification.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
