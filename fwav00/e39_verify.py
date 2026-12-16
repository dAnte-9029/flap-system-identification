"""Independent prefix traversal and pointwise reconstruction from frozen arrays."""
import json
import numpy as np
import pandas as pd
from e39_lock import LOCAL, OUT, REF, DAYS, get, read, same, execute
from e39_score import parts, hit

errors = []
goals = np.array([(m - 4, m + 4) for m in range(5, 26)]).flatten()


def close(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9, equal_nan=False)
    errors.append(float(abs(a - b).max()))


def example():
    g = {}
    for key, h, f in [("PPP", 13, 11), ("PNP", 11, 11), ("PPN", 13, 0), ("PNN", 11, 0)]:
        a = hit(np.tile([h, f], (3, 1)), 10)
        b = hit(np.tile([15, 0], (3, 1)), 10)
        g[key] = int(a) - int(b)
    assert list(g.values()) == [0, 0, 0, 1]
    v = parts(g)
    same([v[k] for k in ("h1", "f1", "h2", "f2", "H", "F")], [0, 0, 1, 1, 0.5, 0.5])


def stream(n, x, k, theta):
    a = np.full(42, 10)
    for j in range(5):
        for t in np.flatnonzero(a == 10):
            progress = (
                x[t, j, 3 + j, 0]
                - n[t, j, 3 + j, 0]
                + sum(n[t, j, -3:, 0]) / 3
                - goals[t]
            )
            if k[t, j] == 1 or (k[t, j] == 2 and progress >= theta[t, j]):
                a[t] = 5 + j
        masked = x[:, 5, :, 0].copy()
        masked[:, 4 + j :] = np.nan
        test = 5 + execute(lambda ix, time: masked[ix, time], n, goals, k, theta)
        same(np.minimum(test, 6 + j), np.minimum(a, 6 + j))
    return a


def settle(src, r, code):
    y = np.ones(42, bool)
    t = np.arange(42)

    def at(m, j):
        return src[m][t, r - 5, j]

    for j in range(12, 15):
        z = at(code[0], r - 1).copy()
        for component, m in enumerate(code[1:]):
            z[:, component] += (at(m, j) - at(m, r - 1))[:, component]
        if len(set(code)) == 1:
            close(z, at(code[0], j))
            z = at(code[0], j)
        y &= (abs(z[:, 0] - goals) <= 2) & (abs(z[:, 1]) <= 10)
    return y


def independent(mode):
    cache = get(mode)
    data = read("data")
    common = get("common")
    codes = ["PPP", "PNN"]
    if mode == "offset":
        codes += ["NNN", "NPP", "PNP", "PPN"]
    with np.load(LOCAL / (mode + ".npz")) as f:
        record = dict(f)
    with np.load(LOCAL / "decisions.npz") as f:
        lock = dict(f)
    aggregate = []
    for d in DAYS:
        f = read(f"facts{d}")
        pol = get(f"policy{d}")
        paths = get(f"paths{d}")
        daily = []
        for z, origin in enumerate(pol["origin"]):
            row = np.flatnonzero(data["origin"] == origin).item()
            i = np.flatnonzero(common["origin"] == origin).item()
            ix = np.flatnonzero(paths["rows"] == row).item()
            fi = np.flatnonzero(f["rows"] == row).item()

            def angle(v):
                return np.degrees(v[..., [4, 0]]) * data["sign"][row]

            n = angle(paths["paths"][ix]).reshape(4, 6, 6, 15, 2)[:, pol["b"][z] // 6]
            x = n.copy()
            if mode == "offset":
                x += (angle(data["t"][row, 6:, :5]) - angle(f["paths"][fi]))[
                    :, None, None
                ]
            b = pol["b"][z] % 6 + 5
            same(b, lock["B"][i])

            def run(m):
                result = stream(n[0], x[m], pol["kind"][z], pol["theta"][z])
                same(result, lock[mode][i, m - int(mode == "raw")])
                return result

            if mode == "offset":
                an = run(0)
            for s in range(3):
                ap = run(s + 1)
                same(ap, cache["A"][i, s])
                same(b, cache["B"][i, s])
                src = {"N": x[0], "P": x[s + 1]}
                v = {}
                for code in codes:
                    a = ap if code[0] == "P" else an
                    for k, r in [("A", a), ("B", b)]:
                        y = settle(src, r, code)
                        same(r, record[code + k + "r"][i, s])
                        same(y, record[code + k][i, s])
                        if code == "PPP":
                            same(y, cache[k + "Y"][i, s])
                        v[code + "_" + k] = y.astype(float)
                    g = v[code + "_A"] - v[code + "_B"]
                    assert not g[a == b].any()
                    v["G_" + code] = g
                for k in "AB":
                    diff = v["PNN_" + k] - v["PPP_" + k]
                    v[k + "_up"] = diff == 1
                    v[k + "_down"] = diff == -1
                    v[k + "_change"] = diff
                rp = v["A_change"] - v["B_change"]
                v["R_P"] = rp
                same(rp, v["G_PNN"] - v["G_PPP"])
                if mode == "offset":
                    cal = pol["A"][z] - pol["B"][z]
                    gap = cal - v["G_PPP"]
                    c = cal - v["G_NNN"]
                    u = v["G_NNN"] - v["G_PNN"]
                    rn = v["G_NNN"] - v["G_NPP"]
                    rem = v["G_NPP"] - v["G_PPP"]
                    close(c + u + rp, gap)
                    close(c + rn + rem, gap)
                    h1 = v["G_PNP"] - v["G_PPP"]
                    f1 = v["G_PPN"] - v["G_PPP"]
                    h2 = v["G_PNN"] - v["G_PPN"]
                    f2 = v["G_PNN"] - v["G_PNP"]
                    same(h1 + f2, rp)
                    same(h2 + f1, rp)
                    v.update(
                        G_cal=cal,
                        C=c,
                        U=u,
                        R_N=rn,
                        other=rem,
                        gap=gap,
                        h1=h1,
                        h2=h2,
                        f1=f1,
                        f2=f2,
                        H=(h1 + h2) / 2,
                        F=(f1 + f2) / 2,
                    )
                daily.append({k: a.mean() for k, a in v.items()})
        aggregate.append(pd.DataFrame(daily).mean())
    table = pd.DataFrame(aggregate, index=DAYS)
    for which in ["daily", "deletions"]:
        ref = pd.read_csv(OUT / (mode + "_" + which + ".csv"), index_col=0)
        for d in DAYS:
            test = table.loc[d] if which == "daily" else table.drop(d).mean()
            close(test, ref.loc[d, test.index])
    summary = pd.read_csv(OUT / "summary.csv", index_col=0)
    close(table.mean(), summary.loc[mode, table.columns])
    old = pd.read_csv(REF / "summary.csv", index_col=0).loc[mode]
    close(table.G_PPP.mean(), old.G)
    if mode == "offset":
        close(table.G_cal.mean(), old.cal_G)
    return table


def moments():
    # Check factual errors via differences of prediction errors, and sums of
    # conditional contributions against the all-exit moments.
    from e39_lock import inputs

    day, _, y, fact, _ = inputs()
    ref = pd.read_csv(OUT / "factual.csv")
    e = fact - y[:, None]
    for row in ref.itertuples():
        x = e[:, :, 12:] - e[:, :, row.r - 1 : row.r]
        x = x[:, :1] if row.model == "N" else x[:, 1:]
        for power in [1, 2]:
            result = np.mean(
                [(x[day == d] ** power).mean((0, 1, 2)) for d in DAYS], axis=0
            )
            close(
                result,
                [row.yaw_mean, row.roll_mean]
                if power == 1
                else [row.yaw_rmse**2, row.roll_rmse**2],
            )
    for _, group in pd.read_csv(OUT / "disagreement.csv").groupby(
        ["scoring", "policy"]
    ):
        g = group.set_index("r")
        close(g.weight.loc[5:].sum(), 1)
        for c in ["yaw", "roll"]:
            for key, col, power in [("mean", "mean", 1), ("mse", "rmse", 2)]:
                v = g.loc[5:, c + "_" + key + "_contrib"]
                close(v, g.weight.loc[5:] * g.loc[5:, c + "_" + col] ** power)
                close(v.sum(), g.at[0, c + "_" + col] ** power)


def main():
    example()
    a = independent("offset")
    b = independent("raw")
    moments()
    decision = json.loads((OUT / "decision.json").read_text())
    assert sum(a.R_P > 1e-9) == decision["positive_days"] == 3
    close(min(a.drop(d).R_P.mean() for d in DAYS), decision["min_deleted"])
    assert (
        a.R_P.mean() < 0
        and b.R_P.mean() < 0
        and a.R_N.mean() < 0
        and a.C.mean() >= 0.01
    )
    assert not decision["passed"] and decision["route"] == "separate_days"
    result = dict(
        discrete_mismatches=0,
        max_abs=max(errors),
        tolerance=1e-9,
        P_cells_per_mode=18018,
        N_cells=6006,
        masked_future=True,
        locked_exits=True,
        interaction=[1, 0.5, 0.5],
        decompositions=2,
        route=decision["route"],
    )
    print(result)
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
