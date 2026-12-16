"""First-confirmation scanner independent of sliding windows and metric aggregation."""
import json
import numpy as np
import pandas as pd
from e37_score import inputs, MODES
from e37_data import read, same, OUT, DAYS
from e37_verify_plan import close, errors


def first_hit(ok):
    count = np.zeros(ok.shape[:-1], int)
    first = np.full(count.shape, 99)
    for j in range(3, ok.shape[-1]):
        count = np.where(ok[..., j], count + 1, 0)
        first = np.where((count == 3) & (first == 99), j + 1, first)
    return first


def examples():
    ok = np.zeros((2, 2, 15), bool)
    ok[0, 0, 9] = True
    ok[0, 1, 7:9] = True
    assert first_hit(ok).min() == 99
    assert first_hit(ok.any(1))[0] == 10
    ok[0, 0, 3:6] = True
    ok[1, 1, 7:10] = True
    same(first_hit(ok), [[6, 99], [99, 10]])
    assert max(first_hit(ok).min(1)) == 10
    ok[1, 1] = False
    ok[1, 1, -3:] = True
    assert max(first_hit(ok).min(1)) == 15
    p = np.array([[0.5, 0.5], [0.25, 0.75]])
    assert p.mean(1).max() == 0.5 and p.max(0).mean() == 0.625


def enumerate_pairs(v, return_pair=False):
    left, right = v.transpose(3, 0, 1, 2, 4)
    ans = np.full(left.shape[:-1], 99)
    pair = np.zeros(ans.shape + (2,), int)
    for a in range(3):
        for i in range(9 * a, 9 * a + 9):
            for j in range(9 * a, 9 * a + 9):
                time = np.maximum(left[..., i], right[..., j])
                if return_pair:
                    pair[time < ans] = [i, j]
                ans = np.minimum(ans, time)
    if return_pair:
        return ans, pair
    return ans


def statistic(v, days, group):
    # One weight for each origin, shared by both deadlines.
    weights = np.array([1 / sum(days == d) if d in group else 0 for d in days]) / len(
        group
    )
    table = np.einsum("i,ijk->jk", weights, v)
    fixed = np.max(table.sum(1)) / 2
    return table, (table[0, 0] + table[1, 1]) / 2 - fixed


def verify(mode, name, z, days, old, choices):
    target = np.c_[np.arange(1, 22), np.arange(9, 30)]
    ok = (abs(z[..., 0][:, :, None, None] - target[..., None, None]) <= 2) & (
        abs(z[..., 1][:, :, None, None]) <= 10
    )
    first = first_hit(ok)
    stored = read(name + mode)
    same(first, stored["first"])
    t = ok[..., 9]
    e = ok[..., 7:10].all(-1)
    for key, q in (("T", t), ("E", e)):
        same(enumerate_pairs(np.where(q, 1, 99)) == 1, stored[key])
    i, s, m, b = np.indices(first.shape[:-1])
    same(t[i, s, m, b, old[i, m, b]].all(3), stored["A0"])
    earliest, pair = enumerate_pairs(first, True)
    same(earliest <= 10, stored["W2"])
    if name == "S27":
        return
    same(earliest <= 15, stored["W3"])
    # The minimizer of max(first shallow, first deep) is feasible at
    # both deadlines whenever any same-prefix pair is feasible there.
    same(pair[..., 0] // 9, pair[..., 1] // 9)
    chosen_times = first[i, s, m, b, pair]
    for limit in (10, 15):
        same((chosen_times <= limit).all(-1), stored[f"W{limit//5}"])
    payments = np.zeros((len(days), 3, 2))
    monitor = pd.read_csv(OUT / "monitor.csv").set_index(
        ["scoring", "day", "deadline", "branch"]
    )
    for j, label in enumerate("SLM"):
        action = choices["pair"][i, j, m, b]
        when = first[i, s, m, b, action]
        for k, deadline in enumerate((2, 3)):
            pass_branch = when <= 5 * deadline
            paid = pass_branch.all(3)
            assert (paid <= (earliest <= 5 * deadline)).all()
            key = label + str(deadline)
            same(paid, stored[key])
            payments[:, j, k] = paid.mean((1, 2))
            for side, branch in enumerate(("shallow", "deep")):
                same(pass_branch[..., side], stored[key + "_" + branch])
                if j != k:
                    continue
                done = pass_branch[..., side]
                eligible = done & (when[..., side] <= 13)
                relapse = np.zeros_like(done)
                for ii, ss, mm in zip(*np.where(eligible)):
                    leaf = action[ii, ss, mm, side]
                    step = when[ii, ss, mm, side]
                    relapse[ii, ss, mm] = not ok[
                        ii, ss, mm, side, leaf, step : step + 2
                    ].all()
                rec = monitor.loc[mode, 0, deadline, branch]
                same(
                    [done.sum(), eligible.sum(), relapse.sum()],
                    rec[["completed", "observable", "breach"]].values,
                )
                weights = np.array([1 / sum(days == d) for d in days])
                close(
                    (weights @ relapse.sum((1, 2))) / (weights @ eligible.sum((1, 2))),
                    rec.rate,
                )
    summary = pd.read_csv(OUT / "summary.csv").set_index("scoring")
    daily = pd.read_csv(OUT / "daily.csv").set_index(["scoring", "day"])
    deleted = pd.read_csv(OUT / "deletions.csv").set_index(["scoring", "removed"])
    vn = choices["prob"].mean(-1).transpose(0, 2, 1)
    for d in [0, *DAYS]:
        cases = (
            [(DAYS, summary.loc[mode])]
            if not d
            else [
                ([d], daily.loc[mode, d]),
                ([x for x in DAYS if x != d], deleted.loc[mode, d]),
            ]
        )
        for group, ref in cases:
            table, V = statistic(payments, days, group)
            close(table.ravel(), ref[["S2", "S3", "L2", "L3", "M2", "M3"]])
            close([V, statistic(vn, days, group)[1]], ref[["V", "V_N"]])
            for limit in (2, 3):
                close(
                    np.mean(
                        [(earliest[days == dd] <= limit * 5).mean() for dd in group]
                    ),
                    ref[f"W{limit}"],
                )


def main():
    examples()
    choices, cohorts = inputs()
    for name, (days, paths, old) in zip(("S27", "S15"), cohorts):
        for mode in MODES:
            verify(mode, name, paths[mode], days, old, choices)
    gate = json.loads((OUT / "gate.json").read_text())
    decision = json.loads((OUT / "decision.json").read_text())
    r = pd.read_csv(OUT / "summary.csv").set_index("scoring")
    assert gate["formal"] and r.at["offset", "V"] < 0.01 and r.at["raw", "V"] < 0
    assert (r.W3 - r.W2 > 1 / 21).all() and (r.V_N < 0.01).all()
    assert decision["route"] == "observed_exit" and not decision["passed"]
    plan = read("plan_check")
    result = dict(
        plan_max_abs=float(plan["max_error"]),
        score_max_abs=max(errors),
        support_witnesses=int(plan["witnesses"]),
        folds=len(DAYS),
        centers=len(days) * 21,
        discrete_mismatches=0,
        native_atol_rtol=1e-5,
        score_atol=1e-9,
        examples=[
            "earliest_pair_both_deadlines",
            "one_point",
            "mixed_leaves",
            "different_times",
            "exact_deadline",
            "fixed_0.50_known_0.625",
        ],
        masked_P=True,
        masked_long_tail_for_short=True,
        reverse_labels=True,
        route=decision["route"],
    )
    print(result)
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
