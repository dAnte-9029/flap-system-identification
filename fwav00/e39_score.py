"""Endpoint-only swaps at motion point r, conditional on immutable exits."""
import json
import numpy as np
import pandas as pd
from e39_lock import inputs, LOCAL, REF, OUT, T, get, same, store, DAYS

EPS = 1e-9
SETS = {"offset": ["PPP", "PNP", "PPN", "PNN", "NNN", "NPP"], "raw": ["PPP", "PNN"]}


def equal(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=EPS)


def parts(g):
    h1 = g["PNP"] - g["PPP"]
    h2 = g["PNN"] - g["PPN"]
    f1 = g["PPN"] - g["PPP"]
    f2 = g["PNN"] - g["PNP"]
    return dict(h1=h1, h2=h2, f1=f1, f2=f2, H=(h1 + h2) / 2, F=(f1 + f2) / 2)


def hit(z, target):
    return (abs(z[..., 0] - target) <= 2).all(-1) & (abs(z[..., 1]) <= 10).all(-1)


def moment(v, weight, mask):
    # weight per event, equal weight on the last three motion points
    w = weight * mask
    mass = w.sum()
    row = dict(weight=mass)
    for j, label in enumerate(["yaw", "roll"]):
        m = (w * v[..., j].mean(-1)).sum()
        q = (w * (v[..., j] ** 2).mean(-1)).sum()
        row.update(
            {
                label + "_mean": m / mass if mass else None,
                label + "_rmse": np.sqrt(q / mass) if mass else None,
                label + "_mean_contrib": m,
                label + "_mse_contrib": q,
            }
        )
    return row


def weights(day):
    return np.array([1 / (len(np.unique(day)) * sum(day == d)) for d in day])


def factual(day, y, fact):
    rows = []
    for r in range(5, 11):
        diff = (fact[:, :, 12:] - fact[:, :, r - 1 : r]) - (
            y[:, None, 12:] - y[:, None, r - 1 : r]
        )
        for model, v in [("N", diff[:, :1]), ("P", diff[:, 1:])]:
            w = weights(day)[:, None] / v.shape[1]
            rows.append(dict(model=model, r=r, **moment(v, w, np.ones(v.shape[:2]))))
    pd.DataFrame(rows).to_csv(OUT / "factual.csv", index=False)


def evaluate(mode, x, day, p, locked):
    i, s, t = np.indices((len(day), 3, 42))
    b = p["b"][i, t]
    obs = locked[mode]
    exits = dict(P=obs[:, -3:], B=locked["B"][i, t])
    if mode == "offset":
        exits["N"] = np.broadcast_to(obs[:, :1], i.shape)
    weights_grid = weights(day)[:, None, None] / 126
    record = {}
    stats = []
    for u in sorted(set(k[0] for k in SETS[mode])):
        for a in "AB":
            r = exits[u if a == "A" else "B"]
            leaf = b // 6 * 6 + r - 5
            src = {"N": 0, "P": s + 1}
            anchor = {m: x[i, j, leaf, r - 1] for m, j in src.items()}
            tail = {m: x[i, j, leaf, 12:] for m, j in src.items()}
            delta = {m: tail[m] - anchor[m][..., None, :] for m in src}
            if u == "P":
                diff = delta["N"] - delta["P"]
                for cut in [0, *range(5, 11)]:
                    stats.append(
                        dict(
                            scoring=mode,
                            policy=a,
                            r=cut,
                            **moment(
                                diff, weights_grid, r == cut if cut else np.ones_like(r)
                            ),
                        )
                    )
            for code in SETS[mode]:
                if code[0] != u:
                    continue
                _, v, w = code
                z = anchor[u][..., None, :] + np.stack(
                    [delta[v][..., 0], delta[w][..., 1]], -1
                )
                if u == v == w:
                    equal(z, tail[u])
                    z = tail[u]
                record[code + a] = hit(z, T[t][..., None])
                record[code + a + "r"] = r
    old = get(mode)
    for a in "AB":
        same(record["PPP" + a], old[a + "Y"])
    g = {}
    values = {}
    for code in SETS[mode]:
        a, bx = [record[code + k] for k in "AB"]
        g[code] = a.astype(float) - bx
        assert not g[code][exits[code[0]] == exits["B"]].any()
        values.update({code + "_A": a, code + "_B": bx, "G_" + code: g[code]})
    for a in "AB":
        before, after = [record[k + a] for k in ["PPP", "PNN"]]
        values[a + "_up"] = ~before & after
        values[a + "_down"] = before & ~after
        values[a + "_change"] = after.astype(float) - before
    values["R_P"] = g["PNN"] - g["PPP"]
    same(values["R_P"], values["A_change"] - values["B_change"])
    if mode == "offset":
        cal = p["A"][i, t] - p["B"][i, t]
        values.update(
            G_cal=cal,
            C=cal - g["NNN"],
            U=g["NNN"] - g["PNN"],
            R_N=g["NNN"] - g["NPP"],
            other=g["NPP"] - g["PPP"],
            gap=cal - g["PPP"],
            **parts(g),
        )
        check(values)
    store(mode, **record)
    return (
        pd.DataFrame({k: v.mean((1, 2)) for k, v in values.items()})
        .groupby(day)
        .mean(),
        stats,
    )


def check(v):
    equal(v["gap"], v["C"] + v["U"] + v["R_P"])
    equal(v["gap"], v["C"] + v["R_N"] + v["other"])
    for h, f in [("h1", "f2"), ("h2", "f1"), ("H", "F")]:
        equal(v["R_P"], v[h] + v[f])


def choose(a, raw, daily, leave):
    pos = int(sum(daily.R_P > EPS))
    lo = float(leave.R_P.min())
    passed = a.R_P >= 0.01 and pos >= 5 and lo > EPS
    comp = (
        "yaw"
        if a.h1 - a.f2 > EPS and a.h2 - a.f1 > EPS
        else "roll"
        if a.f2 - a.h1 > EPS and a.f1 - a.h2 > EPS
        else "joint"
    )
    if passed:
        if min(a.R_N, raw.R_P, a.A_change) > EPS:
            route = comp
        elif a.A_change <= EPS:
            route = "baseline"
        else:
            route = "matched_comparison"
    else:
        route = "separate_days" if a.C >= 0.01 else "roll_trend"
    return dict(
        positive_days=pos,
        min_deleted=lo,
        passed=bool(passed),
        PNN_at_least_one=bool(a.G_PNN >= 0.01),
        component=comp,
        route=route,
    )


def z_reference():
    x = pd.read_csv(REF / "daily.csv").query("scoring=='offset'").set_index("day")
    j = x.Z_dualW - x.B_dualW
    row = {k: 2 * (x[k + "_W"] - x[k + "_dualW"]).mean() for k in "BZ"}
    row.update(
        single_S=x.Z_B.mean(),
        single_W=(x.Z_W - x.B_W).mean(),
        J=j.mean(),
        positive=int(sum(j > EPS)),
        day11=j[11],
        contribution11=j[11] / 7,
        without11=j.drop(11).mean(),
    )
    pd.DataFrame([row]).to_csv(OUT / "Z_reference.csv", index=False)


def main():
    OUT.mkdir(exist_ok=True)
    day, p, y, fact, raw = inputs()
    with np.load(LOCAL / "decisions.npz") as f:
        locked = dict(f)
    same(locked["origin"], p["origin"])
    factual(day, y, fact)
    ref = pd.read_csv(REF / "summary.csv").set_index("scoring")
    tables = {}
    rows = []
    for mode in SETS:
        x = raw + (y[:, None] - fact)[:, :, None] if mode == "offset" else raw
        daily, stats = evaluate(mode, x, day, p, locked)
        rows.extend(stats)
        same(daily.index, DAYS)
        leave = pd.DataFrame([daily.drop(d).mean() for d in DAYS], index=DAYS)
        summary = daily.mean()
        for k, old in [("PPP_A", "A_S"), ("PPP_B", "B_S"), ("G_PPP", "G")]:
            equal(summary[k], ref.at[mode, old])
        if mode == "offset":
            for v in [daily, leave, summary]:
                check(v)
            equal(summary.G_cal, ref.at[mode, "cal_G"])
        tables[mode] = summary
        daily.to_csv(OUT / (mode + "_daily.csv"), index_label="day")
        leave.to_csv(OUT / (mode + "_deletions.csv"), index_label="removed")
        if mode == "offset":
            primary = (daily, leave)
    pd.DataFrame(tables).T.to_csv(OUT / "summary.csv", index_label="scoring")
    pd.DataFrame(rows).to_csv(OUT / "disagreement.csv", index=False)
    z_reference()
    result = choose(tables["offset"], tables["raw"], *primary)
    (OUT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
