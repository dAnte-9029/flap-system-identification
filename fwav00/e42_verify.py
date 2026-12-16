"""Independent terminal-interval oracle, event counts and day-level decision."""
import json
import numpy as np
import pandas as pd
from e42_replay import OUT, DAYS, SPEC, same, cohort, get, read
from e42_score import data, MODES, EPS, ready
from e42_verify_support import all_witnesses

errors = []


def close(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    np.testing.assert_allclose(x, y, atol=EPS, rtol=0, equal_nan=False)
    errors.append(float(np.max(abs(x - y))))


def interval(z):
    # A single admissible center interval for each path; exact comparisons near an edge.
    goal = np.array([(m - 4, m + 4) for m in range(5, 26)]).flatten()
    heading = z[:, -3:, 0]
    lo = heading.max(1)[:, None] - 2
    hi = heading.min(1)[:, None] + 2
    feasible = (lo <= goal) & (hi >= goal)
    ix, j = np.where((abs(lo - goal) < 1e-12) | (abs(hi - goal) < 1e-12))
    feasible[ix, j] = (abs(heading[ix] - goal[j, None]) <= 2).all(1)
    roll = (abs(z[:, -3:, 1]) <= 10).all(1)
    return feasible, feasible & roll[:, None]


def verify_group(b, old, new, step, segment):
    heading, y = interval(np.vstack((old, new)))
    leaf = SPEC[:, 0]
    band = np.array([abs(old[l, k - 2, 1]) <= 10 for l, _, _, _, k, _, _ in SPEC])
    same(ready(old), band)
    for k in np.unique(SPEC[:, 4]):
        altered = old.copy()
        altered[:, k - 1 :] = np.nan
        ix = SPEC[:, 4] == k
        same(ready(altered)[ix], band[ix])
    ok = step & segment & band
    valid = SPEC[:, -1] != -1
    out = []
    for t, l in enumerate(b):
        base = slice(l - l % 6, l - l % 6 + 6)
        group = (leaf >= base.start) & (leaf < base.stop)
        hit = y[36:, t]
        b0 = y[l, t]
        o = y[base, t].any()
        combo = group & ok & hit
        fixed = b0 or (combo & valid & (leaf == l)).any()
        m = o or (combo & valid).any()
        full = o or combo.any()
        loose = o or (group & valid & hit & step & band).any()
        dy = m and not o
        base_heading = heading[base, t].any()
        rec = dict(
            B=b0,
            O0=o,
            OB=fixed,
            O1=m,
            O2=full,
            O_step=loose,
            delta=dy,
            extra=full and not m,
            R_B=fixed and not b0,
            R_old=fixed and not b0 and o,
            R_new=fixed and not o,
            R_joint=m and not o and not fixed,
            yaw_possible=dy and base_heading,
            yaw_missing=dy and not base_heading,
            step_delta=loose and not o,
            range_delta=full and not o,
            legal_all=(group & ok).any(),
        )
        for key, sel in [("any", group), ("fixed", leaf == l)]:
            cand = sel & valid
            states = [
                cand.any(),
                (cand & step).any(),
                (cand & step & segment).any(),
                (cand & ok).any(),
                False,
            ]
            which = states.index(False)
            for j, status in enumerate(
                ["no_window", "no_step", "no_segment", "no_band", "legal"]
            ):
                rec[key + "_" + status] = j == which
        assert int(rec["R_B"]) == int(rec["R_old"]) + int(rec["R_new"])
        assert int(dy) == int(rec["R_joint"]) + int(rec["R_new"])
        out.append(rec)
    return dict(band=band, **{k: np.array([v[k] for v in out]) for k in out[0]})


def recompute(mode, mask, a, rows):
    record = data(mode)
    models = [0] if mode == "N" else [1, 2, 3]
    old_scores = get(mode) if mode != "N" else None
    stats = []
    for d in DAYS:
        policy = get(f"policy{d}")
        old = get(f"paths{d}")
        fact = read(f"facts{d}")
        for j, row in enumerate(old["rows"]):
            i = np.flatnonzero(rows == row).item()
            same(policy["origin"][j], a["origin"][row])
            f = data(f"row{row}")
            same(mask["step"][i], (f["reason"] == "ok").all(0))
            same(mask["block"][i], f["block"][:, 0] != -1)
            ix = np.flatnonzero(fact["rows"] == row).item()

            def convert(v):
                return np.rad2deg(v[..., [4, 0]]) * a["sign"][row]

            for seed, m in enumerate(models):
                shift = (
                    0
                    if mode == "raw"
                    else convert(a["t"][row, 6:, :5]) - convert(fact["paths"][ix, m])
                )
                result = verify_group(
                    policy["b"][j],
                    convert(old["paths"][j, m]) + shift,
                    convert(f["paths"][m]) + shift,
                    mask["step"][i],
                    mask["block"][i],
                )
                for key, v in result.items():
                    same(v, record[key][i, seed])
                if old_scores is not None:
                    same(result["B"], old_scores["BY"][i, seed])
                    same(result["O0"], old_scores["O"][i, seed])
                stats.append(
                    dict(
                        day=d, **{k: v.mean() for k, v in result.items() if k != "band"}
                    )
                )
    assert len(stats) * 42 == (6006 if mode == "N" else 18018)
    return pd.DataFrame(stats).groupby("day").mean()


def csv(file):
    return pd.read_csv(OUT / (file + ".csv"), float_precision="round_trip")


def check(mode, table):
    daily = csv("daily").query("stream==@mode").set_index("day")
    deleted = csv("deletions").query("stream==@mode").set_index("removed")
    summary = csv("summary").set_index("stream").loc[mode]
    orig = OUT.parent / "diagnostics_e41"
    prev = pd.read_csv(orig / "summary.csv").set_index("stream").loc[mode]
    refs = pd.read_csv(orig / "daily.csv").query("stream==@mode").set_index("day")
    table["Z"] = refs.Z_S

    def compare(aggregated, ref):
        close(aggregated.values, ref[aggregated.index].values)
        close(aggregated.OB - max(aggregated.B, aggregated.Z), ref.K)
        close(ref.R_new + ref.R_old, ref.R_B)
        close(ref.O1 - ref.O0, ref.R_new + ref.R_joint)
        close(ref.delta, ref.yaw_possible + ref.yaw_missing)

    compare(table.mean(), summary)
    for d in DAYS:
        compare(table.loc[d], daily.loc[d])
        compare(table.drop(d).mean(), deleted.loc[d])
    close([summary.B, summary.Z], [prev.B_S, prev.Z_S])
    if mode != "N":
        old = (
            pd.read_csv(OUT.parent / "diagnostics_e38/summary.csv")
            .set_index("scoring")
            .loc[mode]
        )
        close(summary.O0, old.O)
    return summary, daily, deleted


def decide(stats):
    (s, daily, leave), (raw, _, _), (n, _, _) = stats
    days = int((daily.delta >= 0.01).sum())
    primary = s.delta >= 1 / 21 and days >= 5 and leave.delta.min() >= 0.01
    cross = min(raw.delta, n.delta) >= 0.01
    positives = int((daily.K > EPS).sum())
    fixed = s.K >= 0.01 and positives >= 5 and leave.K.min() > EPS
    if primary:
        if cross:
            route = "fixed_B" if fixed else "joint"
        else:
            route = "overlap"
    elif fixed:
        route = "rescue_B"
    elif s.step_delta >= 1 / 21:
        route = "command_support"
    elif s.range_delta >= 1 / 21:
        route = "wider_reference"
    else:
        route = "different_task"
    return dict(
        primary=bool(primary),
        days_at_one_point=days,
        minimum_deleted_delta=leave.delta.min(),
        cross=bool(cross),
        K_pass=bool(fixed),
        K_positive=positives,
        minimum_deleted_K=leave.K.min(),
        route=route,
    )


def main():
    mask = data("mask")
    a, rows = cohort()
    checked = data("check_steps")
    segments = all_witnesses()
    same(segments, mask["block"].sum())
    status = csv("path_status")
    assert status["count"].sum() == 144144
    stats = [check(m, recompute(m, mask, a, rows)) for m in MODES]
    decision = decide(stats)
    result = dict(
        discrete_mismatches=0,
        max_abs=max(errors),
        score_atol=EPS,
        native_atol_rtol=1e-5,
        max_prefix_abs=float(mask["max_prefix"]),
        step_audit_starts=7,
        step_audit_model_paths=7056,
        step_witnesses=int(checked["total"]),
        segment_witnesses=segments,
        counts=[36, 210, 42],
        both_bank_signs=True,
        last_k=13,
        no_window_q2_r10=True,
        masked_future=True,
        cells=dict(offset=18018, raw=18018, N=6006),
    )
    for key, val in [("verification", result), ("decision", decision)]:
        print(val)
        (OUT / (key + ".json")).write_text(json.dumps(val, indent=2) + "\n")


if __name__ == "__main__":
    main()
