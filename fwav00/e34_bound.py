"""Stage 3. One shared hindsight LP after scoring the locked N coupling."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
from e34_lock import LOCAL, OUT, DAYS, LOCK
from e34_score import MODES, CAUSES, evaluate, save, read


def solve(day, scenarios, tol):
    # Columns: daily weights (common to every constraint), b[mode,drop,m], t.
    w = np.arange(day.size * 21).reshape(-1, 21)
    b = w.size + np.arange(2 * 8 * 21).reshape(2, 8, 21)
    c = np.zeros(w.size + b.size + 1)
    c[-1] = -1
    eq = lil_matrix((len(day) + 7 * 21, len(c)))
    rhs = np.zeros(eq.shape[0])
    for i, d in enumerate(day):
        eq[i, w[i]] = 1
        rhs[i] = 1 / sum(day == d)
    for j, d in enumerate(DAYS):
        for m in range(21):
            r = len(day) + 21 * j + m
            eq[r, w[day == d, m]] = 1
            rhs[r] = 1 / 21

    mat = lil_matrix((2 * (1 + 8 * (1 + 21 * 3)), len(c)))
    ub = np.zeros(mat.shape[0])
    r = 0
    for h, mode in enumerate(MODES):
        f, y, base = scenarios[mode]
        mat[r, w.ravel()] = -f.ravel() / 7
        mat[r, -1] = 1
        ub[r] = -base - 1 / 21
        r += 1
        for j, drop in enumerate((0, *DAYS)):
            use = day != drop
            nd = 6 if drop else 7
            mat[r, w[use].ravel()] = -y[use].max(2).ravel() / nd
            mat[r, b[h, j]] = 1
            mat[r, -1] = 1
            ub[r] = -0.03 if drop else -0.05
            r += 1
            for m in range(21):
                for a in range(3):
                    mat[r, w[use, m]] = y[use, m, a] / nd
                    mat[r, b[h, j, m]] = -1
                    r += 1
    assert r == len(ub)
    mat, eq = mat.tocsr(), eq.tocsr()
    bounds = [(0, None)] * w.size + [(0, 1 / 21)] * b.size + [(None, None)]
    result = linprog(
        c,
        mat,
        ub,
        eq,
        rhs,
        bounds=bounds,
        method="highs",
        options=dict(
            threads=1,
            parallel=False,
            primal_feasibility_tolerance=tol,
            dual_feasibility_tolerance=tol,
        ),
    )
    assert result.success, result.message
    x = result.x
    # HiGHS reports marginals for the minimization of -t.
    u = result.ineqlin.marginals
    v = result.eqlin.marginals
    low = result.lower.marginals
    high = result.upper.marginals
    stationarity = c - mat.T @ u - eq.T @ v - low - high
    dual = ub @ u + rhs @ v + high[b].sum() / 21
    primal_err = max(
        abs(eq @ x - rhs).max(),
        (mat @ x - ub).max(),
        -x[:-1].min(),
        x[b].max() - 1 / 21,
    )
    dual_err = max(
        abs(stationarity).max(),
        u.max(),
        -low.min(),
        high.max(),
        abs(high[w]).max(),
        abs(low[-1]),
        abs(high[-1]),
    )
    gap = abs(result.fun - dual)
    assert max(primal_err, dual_err, gap) <= 1e-8
    np.savez(LOCAL / "solver.npz", x=x, u=u, v=v, low=low, high=high, w=x[w])
    return x[w], dict(
        primal=-result.fun,
        dual=-dual,
        primal_residual=primal_err,
        dual_residual=dual_err,
        gap=gap,
        variables=len(c),
        equalities=len(rhs),
        inequalities=len(ub),
        tolerance=tol,
    )


def route(R, cert):
    if R["wN"] >= 0:
        p = pd.read_csv(OUT / "planners.csv").query("weight=='wN' and planner=='Pair'")
        return "feedback" if (p.Q_minus_B > 0).all() else "prefix_information"
    if cert["lower"] >= 0:
        return "prediction_and_disturbance"
    if cert["upper"] >= 0:
        return "uncertain"
    routes = [
        "turn_library",
        "turn_library",
        "two_stages",
        "increment",
        "increment",
        "increment",
    ]
    g = pd.read_csv(OUT / "geometry.csv").set_index("scoring")
    a, b = [routes[g.loc[m, list(CAUSES[:6])].to_numpy().argmax()] for m in MODES]
    return a if a == b else "disturbance_assumptions"


def main():
    lock = read(LOCK)
    day = lock["day"]
    tables = [
        pd.read_csv(OUT / (k + ".csv"), float_precision="round_trip")
        for k in ["summary", "daily", "deletions", "conditions"]
    ]
    assert set(tables[3].weight) == {"w0", "wN"} and len(tables[3]) == 36
    R = tables[3].groupby("weight").margin.min().to_dict()
    scenarios = {}
    for mode in MODES:
        data = read(LOCAL / (mode + ".npz"))
        f = data["F"].mean(1)
        scenarios[mode] = (f, data["Y"].mean(1), (lock["w0"] * f).sum() / 7)
    for tol in (1e-9, 1e-10):
        w, cert = solve(day, scenarios, tol)
        rows = evaluate("star", w, day, scenarios)
        direct = min(r["margin"] for r in rows[3])
        cert["direct_error"] = abs(direct - cert["primal"])
        assert cert["direct_error"] <= 1e-8 and direct >= max(R.values()) - 1e-8
        cert.update(
            lower=min(direct, cert["primal"], cert["dual"]),
            upper=max(direct, cert["primal"], cert["dual"]),
        )
        if not cert["lower"] < 0 <= cert["upper"]:
            break
    R["star"] = direct
    save([df.to_dict("records") + extra for df, extra in zip(tables, rows)])
    tight = {
        k: [
            r.scoring + "/" + r.test
            for r in pd.read_csv(OUT / "conditions.csv").itertuples()
            if r.weight == k and abs(r.margin - val) < 1e-9
        ]
        for k, val in R.items()
    }
    result = dict(R=R, tight=tight, route=route(R, cert), certificate=cert)
    (OUT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
