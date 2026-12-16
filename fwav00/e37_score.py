"""Settle only locked plans, using common shifts at all fifteen time points."""
import numpy as np
import pandas as pd
import json
from e27_solve import directed
from e30_eval import dataset
from e33_replay import LOCAL as E33
from e37_data import OUT, read, lock, DAYS, same
from e37_plan import GOALS, EPS

MODES = ("offset", "raw")
NAMES = "SLM"


def inputs():
    choices = read("choices")
    a = read("data")
    keep = read("support")["keep"]
    same(choices["origin"], a["origin"][keep])
    same(choices["day"], a["day"][keep])
    _, _, p, _, f, y, idx, _ = dataset()
    same(p["origin"][idx], a["origin"][a["S"]])
    with np.load(E33 / "plans.npz") as plan:
        same(plan["origin"], p["origin"][idx])
        old = plan["pairs"][:, 0]
    long = []
    short = []
    for d in DAYS:
        frame = pd.read_pickle(E33 / f"paths{d}.pkl")
        rows = (a["day"] == d) & a["S"]
        order = pd.MultiIndex.from_product([a["origin"][rows], [17, 29, 43], range(27)])
        native = frame.set_index(["origin", "seed", "leaf"], verify_integrity=True).loc[
            order, "path"
        ]
        short.append(np.stack(native).reshape(-1, 3, 27, 10, 5))
        paths = read(f"paths{d}")
        fact = read(f"facts{d}")
        sel = keep[paths["rows"]]
        ids = paths["rows"][sel]
        same(ids, fact["rows"][keep[fact["rows"]]])
        predictions = paths["paths"][sel, 1:]
        facts = fact["paths"][keep[fact["rows"]], 1:]
        long.append((predictions, facts))
    assert (np.diff(a["day"]) >= 0).all()
    raw = directed(np.concatenate(short), a["sign"][a["S"], None, None, None, None])
    delta = (y[idx] - f[1:, idx]).transpose(1, 0, 2, 3)
    sign = a["sign"][keep, None, None]
    pr, fa = map(np.concatenate, zip(*long))
    raw3 = directed(pr, sign[:, None, None])
    diff = directed(a["t"][keep, 6:, :5], sign)[:, None] - directed(fa, sign[:, None])
    sel = keep[a["S"]]
    same(raw3[:, :, :, :10], raw[sel])
    same(diff[:, :, :10], delta[sel])
    short = dict(raw=raw, offset=raw + delta[:, :, None])
    extended = dict(raw=raw3, offset=raw3 + diff[:, :, None])
    return choices, [
        (a["day"][a["S"]], short, old),
        (choices["day"], extended, old[sel]),
    ]


def scan(z):
    goals, idx = np.unique(GOALS, return_inverse=True)
    ok = (abs(z[..., 0, None] - goals) <= 2) & (abs(z[..., 1, None]) <= 10)
    triple = ok[..., 3:-2, :] & ok[..., 4:-1, :] & ok[..., 5:, :]
    first = np.where(triple.any(-2), triple.argmax(-2) + 6, 99)

    def sides(v):
        return v[..., idx.reshape(21, 2)].transpose(0, 1, 3, 4, 2)

    rules = dict(
        T=sides(ok[..., 9, :]), E=sides(triple[..., 4, :]), W2=sides(first <= 10)
    )
    if z.shape[3] == 15:
        rules["W3"] = sides(first <= 15)
    scores = {}
    for key, v in rules.items():
        scores[key] = v.reshape(*v.shape[:-1], 3, 9).any(-1).all(-2).any(-1)
    T, E, W = scores["T"], scores["E"], scores["W2"]
    assert (E <= T).all() and (E <= W).all()
    scores.update(hold_loss=T & ~E, early_gain=W & ~E, T_only=T & ~W, W2_only=W & ~T)
    if "W3" in scores:
        assert (W <= scores["W3"]).all()
        extra = scores["W3"] & ~W
        left, right = rules["W2"].any(-1).transpose(3, 0, 1, 2)
        scores.update(
            extra=extra,
            missing_shallow=extra & ~left & right,
            missing_deep=extra & left & ~right,
            missing_both=extra & ~left & ~right,
            incompatible=extra & left & right,
        )
        same(
            extra.astype(int),
            sum(
                scores[k].astype(int)
                for k in (
                    "missing_shallow",
                    "missing_deep",
                    "missing_both",
                    "incompatible",
                )
            ),
        )
    return scores, rules, sides(first), ok, idx.reshape(21, 2)


def chosen(values, pair):
    return np.take_along_axis(values, pair[:, None, :, :, None], axis=-1)[..., 0]


def execution(pairs, first, ok, idx):
    event = {}
    records = []
    for j, name in enumerate(NAMES):
        when = chosen(first, pairs[:, j])
        for limit in (10, 15):
            done = when <= limit
            key = name + str(limit // 5)
            event[key] = done.all(-1)
            event[key + "_shallow"] = done[..., 0]
            event[key + "_deep"] = done[..., 1]
            if (name, limit) in (("S", 10), ("L", 15)):
                i, s, m, b = np.indices(when.shape)
                enough = done & (when <= 13)
                broken = np.zeros_like(enough)
                for lag in [0, 1]:
                    broken |= (
                        enough
                        & ~ok[
                            i,
                            s,
                            pairs[i, j, m, b],
                            np.minimum(when + lag, 14),
                            idx[m, b],
                        ]
                    )
                records.append((limit // 5, done, enough, broken))
        assert (event[name + "2"] <= event[name + "3"]).all()
    for j, k in ((0, 1), (0, 2), (1, 2)):
        key = NAMES[j] + NAMES[k]
        event[key + "_prefix"] = pairs[:, j, :, 0] // 9 != pairs[:, k, :, 0] // 9
        event[key + "_pair"] = (pairs[:, j] != pairs[:, k]).any(-1)
    return event, records


def value(h):
    mean = np.array([(h[k + "2"] + h[k + "3"]) / 2 for k in NAMES])
    jc = (h["S2"] + h["L3"]) / 2
    fixed = mean.max()
    v = jc - fixed
    g2 = h["S2"] - h["L2"]
    g3 = h["L3"] - h["S3"]
    assert v <= min(g2, g3) / 2 + EPS <= h["SL_pair"] / 2 + 2 * EPS
    return dict(
        JS=mean[0],
        JL=mean[1],
        JM=mean[2],
        JC=jc,
        fixed=fixed,
        best="/".join(k for k, j in zip(NAMES, mean) if j == fixed),
        V=v,
        g2=g2,
        g3=g3,
        extra_S=h["S3"] - h["S2"],
    )


def aggregate(days, group, event, prob=None):
    def avg(v):
        return np.mean([v[days == d].mean() for d in group])

    r = {k: avg(v) for k, v in event.items()}
    if prob is not None:
        n = {
            k + str(j + 2): avg(prob[:, j, i])
            for i, k in enumerate(NAMES)
            for j in range(2)
        }
        n["SL_pair"] = r["SL_pair"]
        vn = value(n)["V"]
        assert vn >= -EPS
        r.update(**value(r), V_N=vn)
    return r


def monitor(days, mode, records):
    rows = []
    for deadline, done, enough, broken in records:
        for j, branch in enumerate(("shallow", "deep")):
            for d in [0, *np.unique(days)]:
                use = days == d if d else np.ones(len(days), bool)

                def mean(x):
                    return np.mean(
                        [x[days == v, ..., j].mean() for v in np.unique(days[use])]
                    )

                counts = [int(v[use, ..., j].sum()) for v in (done, enough, broken)]
                rows.append(
                    dict(
                        scoring=mode,
                        day=d,
                        deadline=deadline,
                        branch=branch,
                        completed=counts[0],
                        observable=counts[1],
                        insufficient=counts[0] - counts[1],
                        breach=counts[2],
                        observable_mass=mean(enough),
                        breach_mass=mean(broken),
                        rate=mean(broken) / mean(enough) if counts[1] else np.nan,
                        pooled=counts[2] / counts[1] if counts[1] else np.nan,
                    )
                )
    return rows


def decide(summary, daily, leave):
    gate = json.loads((OUT / "gate.json").read_text())
    a, b = summary
    positive = sum(int(r["V"] > EPS) for r in daily if r["scoring"] == "offset")
    minimum = min(r["V"] for r in leave if r["scoring"] == "offset")
    passed = bool(
        gate["formal"]
        and a["V"] >= 0.01
        and positive >= 5
        and minimum > EPS
        and b["V"] > EPS
    )
    if not gate["formal"]:
        route = "extrapolation_or_support"
    elif passed:
        route = "deadline_feedback"
    elif max(a["extra"], b["extra"]) < 1 / 21:
        route = "turn_exit_library"
    elif a["V_N"] >= 0.01 and min(a["V"], b["V"]) <= EPS:
        route = "ranking"
    else:
        route = "observed_exit"
    return dict(passed=passed, positive_days=positive, min_deleted=minimum, route=route)


def main():
    choices, cohorts = inputs()
    windows = []
    summary = []
    daily = []
    leave = []
    rates = []
    for name, (days, paths, old) in zip(("S27", "S15"), cohorts):
        for mode in MODES:
            event, rules, first, ok, idx = scan(paths[mode])
            event["A0"] = chosen(rules["T"], old).all(-1)
            group = np.unique(days)
            windows.append(
                dict(
                    sample=name,
                    scoring=mode,
                    n=len(days),
                    **aggregate(days, group, event),
                )
            )
            if name == "S27":
                ref = (
                    pd.read_csv(OUT.with_name("diagnostics_e36") / "summary.csv")
                    .set_index("scoring")
                    .loc[mode]
                )
                np.testing.assert_allclose(
                    [windows[-1]["T"], windows[-1]["A0"]],
                    [ref.A_F, ref.A0_H],
                    atol=EPS,
                    rtol=0,
                )
            else:
                payments, records = execution(choices["pair"], first, ok, idx)
                rates.extend(monitor(days, mode, records))
                event.update(payments)

                def stats(ds):
                    return aggregate(days, ds, event, choices["prob"])

                summary.append(dict(scoring=mode, **stats(group)))
                for d in group:
                    daily.append(
                        dict(scoring=mode, day=d, n=sum(days == d), **stats([d]))
                    )
                    leave.append(
                        dict(scoring=mode, removed=d, **stats(group[group != d]))
                    )
            lock(name + mode, first=first, **event)
        if name == "S27":
            pd.DataFrame(windows).to_csv(OUT / "windows.csv", index=False)
    for key, rows in [
        ("windows", windows),
        ("summary", summary),
        ("daily", daily),
        ("deletions", leave),
        ("monitor", rates),
    ]:
        pd.DataFrame(rows).to_csv(OUT / (key + ".csv"), index=False)
    decision = decide(summary, daily, leave)
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(decision)


if __name__ == "__main__":
    main()
