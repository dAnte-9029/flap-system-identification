"""E15: infer persistent input effectiveness from unlabelled synthetic trajectories."""
import argparse
import csv
import json
import math
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import logsumexp

import e13_control as base
from e13_control import ACTIONS, C, DT, GOALS, REPS, T, TEST, TOL, check, choose, cost, rmse
from e14_history import direction

OUT = Path(__file__).resolve().parent / "diagnostics_e15"
SEED, TRAIN, P, Q = 150015, 512, 5, 3.5
GAINS = np.array([.28, .52])
LABELS = "ABCD"
MODES = ("weak", "strong")
RULES = ("X", "H", "X_star", "H_star")
STARTS = ((.5, .2, .6, 2., .5, .5), (.75, .35, .45, 1., .8, .9))
BOUNDS = ((.05, .95), (.02, 1.), (.02, 1.), (.1, 8.), (.001, .999), (.001, .99))
OPTIONS = dict(maxiter=500, ftol=1e-11, gtol=1e-7, maxls=50)
NAMES = ("a", "b1", "b2", "sigma", "lam", "rho")
LAG = np.abs(np.subtract.outer(np.arange(P+T), np.arange(P+T)))


def draws(r):
    train, test, audit = [np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, r, j])))
                          for j in range(3)]
    training = (train.integers(2, size=TRAIN), train.standard_normal((TRAIN, 23)),
                train.standard_normal((TRAIN, 41)))
    evaluation = (test.permutation(np.repeat([0, 1], TEST//2)), test.standard_normal((TEST, 23)),
                  test.standard_normal((TEST, T, 3)))
    return training, evaluation, audit.standard_normal((TEST, 3))


# Synthetic generator. No initial state replication or hidden-state resampling.
def step(s, u, b, z):
    d = .85*s[:, 2] + np.sqrt(1-.85**2)*z[:, 0]
    phi = .6*s[:, 0] + b*u + 1.2*d + .9*z[:, 1]
    rate = .55*s[:, 1] + .45*C*phi + 2*z[:, 2]
    return np.column_stack((phi, rate, d))


def prefix(w, b):
    phi = np.sqrt(12)*w[:, 0]
    s = np.empty((len(w), P+1, 3))
    s[:, 0] = np.column_stack((phi, C*phi+3*w[:, 1], w[:, 2]))
    blocks = w[:, 3:].reshape(-1, P, 4)
    u = 3*blocks[:, :, 0]
    for j in range(P):
        s[:, j+1] = step(s[:, j], u[:, j], b, blocks[:, j, 1:])
    return s, u


def training_log(labels, w, z):
    b = GAINS[labels]
    history, past = prefix(w, b)
    s = np.empty((len(w), P+T+1, 3))
    s[:, :P+1] = history
    u = np.empty((len(w), P+T))
    u[:, :P] = past
    m = 8+5*z[:, 0]
    explore = 3*z[:, 1:11]
    future = z[:, 11:].reshape(-1, T, 3)
    nominal = s[:, P].copy()
    nominal[:, 2] = 0.
    for j in range(T):
        i = P+j
        err = s[:, i, :2]-nominal[:, :2]
        u[:, i] = m+explore[:, j]-.8*err[:, 0]-.35*err[:, 1]
        nominal = step(nominal, m, .40, np.zeros_like(nominal))
        s[:, i+1] = step(s[:, i], u[:, i], b, future[:, j])

    # Reconstruct commands from the independent E13 nominal trajectory.
    ref = base.execute(history[:, -1, :2], np.tile(m[:, None], (1, T)), np.zeros((len(w), T, 2)))
    diff = s[:, P:-1, :2]-ref.x[:, :-1]
    check(u[:, P:], m[:, None]+explore-diff @ [.8, .35])
    check(u[:, P], m+explore[:, 0])
    check(u[:, :P], 3*w[:, 3::4])
    innovations = np.concatenate((w[:, 3:].reshape(-1, P, 4)[:, :, 1:], future), axis=1)
    phi, rate, d = s.transpose(2, 0, 1)
    check(d[:, 1:]-.85*d[:, :-1], np.sqrt(1-.85**2)*innovations[:, :, 0])
    check(phi[:, 1:]-.6*phi[:, :-1]-b[:, None]*u, 1.2*d[:, 1:]+.9*innovations[:, :, 1])
    check(rate[:, 1:]-.55*rate[:, :-1]-.45*C*phi[:, 1:], 2*innovations[:, :, 2])
    return s[:, :, :2].copy(), u


def execute(s0, b, plans, noise):
    s = s0
    y = np.zeros(len(plans))
    for t in range(T):
        s = step(s, plans[:, t], b, noise[:, t])
        y += DT*s[:, 1]
    return y


def truth():
    h = base.execute(np.zeros((T, 2)), np.eye(T), np.zeros((T, T, 2))).y
    tau = []
    pulses = np.eye(30).reshape(30, T, 3)
    n = execute(np.zeros((30, 3)), GAINS[0], np.zeros((30, T)), pulses)
    for b in GAINS:
        y = execute(np.zeros((4, 3)), b, ACTIONS, np.zeros((4, T, 3)))
        tau.append(y-y[0])
        check(tau[-1], (b/.40)*((ACTIONS-ACTIONS[0]) @ h))
        for plan, val in zip(ACTIONS, y):
            check(execute(np.zeros((30, 3)), b, np.tile(plan, (30, 1)), pulses)-val, n)
    tau = np.array(tau)
    costs = abs(tau-Q)
    np.testing.assert_array_equal(costs.argmin(axis=1), [2, 1])
    regret = costs-costs.min(axis=1, keepdims=True)
    check(regret[[0, 1], [2, 1]], 0.)
    fixed = int(costs.mean(axis=0).argmin())
    assert fixed == 1 and np.all(costs[:, 1] < costs[:, 0]) and np.all(costs[:, 2] < costs[:, 3])
    cb = costs[:, 2]-costs[:, 1]
    return dict(tau=tau, costs=costs, fixed=fixed, fixed_loss=regret[:, fixed].mean(),
                threshold=-cb[0]/(cb[1]-cb[0]), h=h, n=n, sigma=np.linalg.norm(n))


# Estimator. Each latent component spans the entire residual vector.
def covariance(sigma, lam, rho):
    return sigma**2*((1-lam)*np.eye(P+T) + lam*rho**LAG)


def residuals(phi, u, a, gains):
    return (phi[:, 1:]-a*phi[:, :-1])[:, None, :] - u[:, None, :]*np.asarray(gains)[None, :, None]


def gaussian(e, L):
    n = len(L)
    white = solve_triangular(L, e.reshape(-1, n).T, lower=True)
    ll = -.5*(n*np.log(2*np.pi)+2*np.log(np.diag(L)).sum()+(white**2).sum(axis=0))
    return ll.reshape(e.shape[:-1]), white


def objective(theta, phi, u):
    a, b1, b2, sd, lam, rho = theta
    K = covariance(sd, lam, rho)
    L = np.linalg.cholesky(K)
    e = residuals(phi, u, a, [b1, b2])
    ll, white = gaussian(e, L)
    total = logsumexp(ll-np.log(2.), axis=1)
    weights = np.exp(ll-np.log(2.)-total[:, None])/len(u)
    alpha = solve_triangular(L.T, white).T.reshape(e.shape)
    weighted = weights[:, :, None]*alpha
    grad = [-np.sum(weighted.sum(axis=1)*phi[:, :-1]), *(-np.sum(weighted*u[:, None], axis=(0, 2)))]
    # d NLL / d K along each covariance derivative, without an explicit inverse.
    outer = weighted.reshape(-1, P+T).T @ alpha.reshape(-1, P+T)
    for dK in (2*K/sd, sd**2*(rho**LAG-np.eye(P+T)), sd**2*lam*LAG*rho**(LAG-1)):
        grad.append(.5*(np.trace(cho_solve((L, True), dK))-np.sum(outer*dK)))
    return -total.mean(), np.array(grad)


@dataclass(frozen=True)
class Params:
    a: float
    gains: np.ndarray
    f: float
    k: float
    xi: float
    K: np.ndarray


def fit(x, u, r, tables):
    assert x.dtype == u.dtype == np.float64 and x.shape == (TRAIN, P+T+1, 2)
    phi, rate = x.transpose(2, 0, 1)
    X = np.column_stack((rate[:, :-1].ravel(), phi[:, 1:].ravel()))
    y = rate[:, 1:].ravel()
    coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    assert rank == 2
    xi = rmse(y-X @ coef)
    candidates = []
    for j, start in enumerate(STARTS):
        sol = minimize(objective, start, args=(phi, u), method="L-BFGS-B", jac=True,
                       bounds=BOUNDS, options=OPTIONS)
        hits = [name for name, v, (lo, hi) in zip(NAMES, sol.x, BOUNDS) if min(v-lo, hi-v) <= TOL]
        valid = bool(sol.success and np.isfinite(sol.fun) and np.isfinite(sol.x).all())
        tables["solvers"].append(dict(r=r, start=j, success=valid, status=sol.status,
                                      message=sol.message, iterations=sol.nit, evaluations=sol.nfev,
                                      NLL=sol.fun, bounds_hit="|".join(hits) or "none",
                                      **dict(zip(NAMES, sol.x))))
        if valid:
            candidates.append((sol.fun, j, sol.x))
    if not candidates:
        raise RuntimeError(f"No successful training solution for repeat {r}")
    loss, j, (a, b1, b2, sd, lam, rho) = min(candidates, key=lambda item: item[0])
    b = np.sort([b1, b2])
    f, k = coef
    tables["parameters"].append(dict(r=r, chosen_start=j, NLL=loss, a=a, weak=b[0], strong=b[1],
                                     gap=b[1]-b[0], sigma=sd, lam=lam, rho=rho, f=f, k=k, xi_var=xi**2))
    return Params(a, b, f, k, xi, covariance(sd, lam, rho))


def x_cov(model, b):
    # 17 unit inputs: two initial sources, u[5], correlated roll noise, rate noise.
    w = np.eye(17)
    phi = np.sqrt(12)*w[:, 0]
    rate = C*phi+3*w[:, 1]
    eta = w[:, 7:12] @ np.linalg.cholesky(model.K[:P, :P]).T
    for j in range(P):
        phi = model.a*phi+b*(3*w[:, 2+j])+eta[:, j]
        rate = model.f*rate+model.k*phi+model.xi*w[:, 12+j]
    G = np.stack((phi, rate))
    return G @ G.T


def posterior(ll):
    return np.exp(ll[:, 1]-logsumexp(ll, axis=1))


def current_probability(model, x0):
    return posterior(np.column_stack([gaussian(x0, np.linalg.cholesky(x_cov(model, b)))[0]
                                      for b in model.gains]))


def forecast(model, b, x0, eta):
    phi = x0[:, :1]
    rate = x0[:, 1:2]
    y = np.zeros((len(x0), 4))
    for t in range(T):
        phi = model.a*phi+b*ACTIONS[:, t]+eta[:, t:t+1]
        rate = model.f*rate+model.k*phi
        y += DT*rate
    return y


def mix(p, values):
    return (1-p[:, None])*values[0]+p[:, None]*values[1]


def decision(p, tau):
    costs = mix(p, abs(tau-Q))
    action = np.argmax(costs <= costs.min(axis=1, keepdims=True)+TOL, axis=1)
    return dict(p=p, increment=mix(p, tau), expected=costs, action=action)


def infer(model, x, u):
    assert x.shape[1:] == (P+1, 2) and u.shape[1:] == (P,)
    x0 = x[:, -1]
    y = np.vstack([forecast(model, b, np.zeros((1, 2)), np.zeros((1, T))) for b in model.gains])
    tau = y-y[:, :1]
    x_rule = decision(current_probability(model, x0), tau)
    e = residuals(x[:, :, 0], u, model.a, model.gains)
    L = np.linalg.cholesky(model.K[:P, :P])
    p = posterior(gaussian(e, L)[0])
    h_rule = decision(p, tau)
    conditional = cho_solve((L, True), e.reshape(-1, P).T).T @ model.K[P:, :P].T
    conditional = conditional.reshape(len(x), 2, T)
    direct = mix(p, [forecast(model, b, x0, conditional[:, j]) for j, b in enumerate(model.gains)])
    center = direct.mean(axis=1, keepdims=True)
    for rule in (x_rule, h_rule):
        inc = rule["increment"]
        rule["absolute"] = center+inc-inc.mean(axis=1, keepdims=True)
        rule["absolute_choice"] = choose(rule["absolute"])
        check(rule["absolute"].mean(axis=1, keepdims=True), center)
    check(h_rule["absolute"], direct)
    return tau, {"X": x_rule, "H": h_rule}, center[:, 0]


# Scorer: oracle probabilities depend only on the same visible information.
def oracle(x, u, ref):
    K = 1.44*.85**LAG + .81*np.eye(P+T)
    true_model = Params(.60, GAINS, .55, .45*C, 2., K)
    covs, log_x, log_h = [], [], []
    for b in GAINS:
        # Marginal of the full 17-observation prefix via 23 physical sources.
        pre, controls = prefix(np.eye(23), b)
        joint = np.column_stack((np.dstack((pre[:, :-1, :2], controls)).reshape(23, -1), pre[:, -1, :2]))
        cov = (joint.T @ joint)[-2:, -2:]
        check(cov, x_cov(true_model, b))
        covs.append(cov)
        log_x.append(gaussian(x[:, -1], np.linalg.cholesky(cov))[0])
        err = np.diff(x[:, :, 0], axis=1)+.4*x[:, :-1, 0]-b*u
        log_h.append(gaussian(err, np.linalg.cholesky(K[:P, :P]))[0])
    rules = {}
    for name, logs in (("X_star", log_x), ("H_star", log_h)):
        p = posterior(np.column_stack(logs))
        rule = decision(p, ref["tau"])
        diff = ref["costs"][:, 2]-ref["costs"][:, 1]
        np.testing.assert_array_equal(rule["action"], np.where(
            (p-ref["threshold"])*(diff[1]-diff[0]) >= -TOL, 1, 2))
        rules[name] = rule
    return rules, np.array(covs)


def reveal(s, labels, noise, ref):
    plans = np.tile(ACTIONS, (len(s), 1))
    x0 = s[:, -1].repeat(4, axis=0)
    b = GAINS[labels].repeat(4)
    paired = noise.repeat(4, axis=0)
    mu = execute(x0, b, plans, np.zeros_like(paired)).reshape(-1, 4)
    noisy = execute(x0, b, plans, paired).reshape(-1, 4)
    check(noisy, mu+(noise.reshape(len(s), -1) @ ref["n"])[:, None])
    for values in (mu, noisy):
        check(values-values[:, :1], ref["tau"][labels])
    return mu, noisy


def audit_predictions(model, s, u, labels, noise, future, audit, tau, locked, center):
    # Destroy unobserved quantities before reprojecting the evaluation records.
    labels[:] = 1-labels
    noise.fill(np.nan)
    future.fill(np.nan)
    s[:, :, 2] = np.nan
    other, again, new_center = infer(model, s[:, :, :2], u)
    check(other, tau)
    check(new_center, center)
    for name, rule in again.items():
        for k, values in rule.items():
            check(values, locked[name][k])
    replaced = s[:, :, :2].copy()
    replaced[:, :-1] = np.roll(replaced[:, :-1], 1, axis=0)
    _, changed, _ = infer(model, replaced, np.roll(u, 1, axis=0))
    for k in ("p", "increment", "expected", "action"):
        check(changed["X"][k], locked["X"][k])
    # Batch composition and ordering must not enter single-origin inference.
    _, single, one_center = infer(model, s[:1, :, :2], u[:1])
    check(one_center, center[:1])
    for name, rule in single.items():
        for k, values in rule.items():
            check(values, locked[name][k][:1])
        shifted = tau[None, :, :] + audit[:, :2, None]
        increments = shifted-shifted[:, :, :1]
        p = locked[name]["p"][:, None]
        adjusted = (1-p)*abs(increments[:, 0]-Q) + p*abs(increments[:, 1]-Q)
        check(adjusted, locked[name]["expected"])
        choice = np.argmax(adjusted <= adjusted.min(axis=1, keepdims=True)+TOL, axis=1)
        np.testing.assert_array_equal(choice, locked[name]["action"])
        y = locked[name]["absolute"]+audit[:, 2:3]
        check(y-y[:, :1], locked[name]["increment"])


def score(r, rules, labels, mu, ref, tables):
    costs = ref["costs"][labels]
    optimal = costs.min(axis=1)
    fixed = ref["fixed"]
    baseline = (costs[:, fixed]-optimal).mean()
    check(baseline, ref["fixed_loss"])
    reset = (ref["costs"]-ref["costs"].min(axis=1, keepdims=True)).mean(axis=0)
    check(reset.min(), baseline)
    metrics = {}
    for method, rule in rules.items():
        p, action = rule["p"], rule["action"]
        err = rule["increment"]-ref["tau"][labels]
        centered = err-err.mean(axis=1, keepdims=True)
        actual = costs[np.arange(TEST), action]
        loss = actual-optimal
        assert loss.min() >= -TOL
        row = dict(r=r, method=method, Brier=np.mean((p-labels)**2), accuracy=np.mean((p >= .5)==labels),
                   R_act=rmse(centered), L_inc=loss.mean(), cost=actual.mean(), best=optimal.mean(),
                   vs_B=baseline-loss.mean())
        tables["metrics"].append(row)
        metrics[method] = row
        for j, mode in enumerate(MODES):
            mask = labels == j
            assert mask.sum() == TEST//2
            tables["by_mode"].append(dict(r=r, method=method, mode=mode, p=p[mask].mean(),
                                          accuracy=((p[mask] >= .5)==j).mean(), R_act=rmse(centered[mask]),
                                          BA_bias=err[mask, 1].mean(), BA_rmse=rmse(err[mask, 1]),
                                          CA_bias=err[mask, 2].mean(), CA_rmse=rmse(err[mask, 2]),
                                          L_inc=loss[mask].mean(), cost=actual[mask].mean(),
                                          **{a: np.mean(action[mask]==i) for i, a in enumerate(LABELS)}))
        if method in ("X", "H"):
            rescore = reset[action]
            assert np.all(rescore >= baseline-TOL)
            tables["redraw"].append(dict(r=r, method=method, L_inc=rescore.mean(),
                                         excess_over_B=rescore.mean()-baseline))
    abs_cost = cost(mu, ref["sigma"])
    best = abs_cost.min(axis=2)

    def regret(actions):
        return np.take_along_axis(abs_cost, actions[:, :, None], axis=2)[:, :, 0]-best

    check(regret(choose(mu)), 0.)
    x, h = (rules[name]["absolute_choice"] for name in ("X", "H"))
    lx, lh = regret(x), regret(h)
    change = x != h
    for j, goal in enumerate(GOALS):
        tables["goals"].append(dict(r=r, goal=goal, L_X=lx[:, j].mean(), L_H=lh[:, j].mean(),
                                    delta=(lx[:, j]-lh[:, j]).mean(), changed=change[:, j].mean()))
    pairs = dict(primary=(metrics["X"]["L_inc"], metrics["H"]["L_inc"]),
                 oracle=(metrics["X_star"]["L_inc"], metrics["H_star"]["L_inc"]),
                 response=(metrics["X"]["R_act"], metrics["H"]["R_act"]),
                 fixed=(baseline, metrics["H"]["L_inc"]),
                 absolute=(lx.mean(axis=1).mean(), lh.mean(axis=1).mean()))
    for name, (left, right) in pairs.items():
        tables["paired"].append(dict(r=r, comparison=name, left=left, right=right, delta=left-right))
    tables["changes"].append(dict(r=r, changed_abs=change.mean(),
                                  changed_inc=np.mean(rules["X"]["action"] != rules["H"]["action"])))


def repeat(r, tables, ref):
    training, evaluation, audit = draws(r)
    model = fit(*training_log(*training), r, tables)
    labels, w, noise = evaluation
    s, u = prefix(w, GAINS[labels])
    x = s[:, :, :2].copy()
    tau, rules, center = infer(model, x, u)
    theoretical, covs = oracle(x, u, ref)
    rules.update(theoretical)
    for rule in rules.values():
        for value in rule.values():
            value.setflags(write=False)
    tau.setflags(write=False)
    center.setflags(write=False)

    mu, noisy = reveal(s, labels, noise, ref)
    audit_predictions(model, s.copy(), u, labels.copy(), noise.copy(), noisy, audit, tau, rules, center)
    score(r, rules, labels, mu, ref, tables)
    for j, mode in enumerate(MODES):
        tables["increments"].append(dict(r=r, mode=mode, **dict(zip(LABELS, tau[j]))))
    compact = pd.DataFrame(dict(r=r, origin=np.arange(TEST), strong=labels, center=center, mu_A=mu[:, 0]))
    for name, rule in rules.items():
        compact["p_"+name] = rule["p"]
        compact["choice_"+name] = np.array(list(LABELS))[rule["action"]]
        if name in ("X", "H"):
            compact[[name+"_"+a for a in LABELS]] = rule["increment"]
    tables["compact"].append(compact)
    return covs


def write_json(filename, data):
    (OUT / filename).write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False)+"\n")


def save(tables, ref, covs):
    frames = {k: pd.concat(v, ignore_index=True) if k=="compact" else pd.DataFrame(v)
              for k, v in tables.items()}
    sizes = dict(compact=TEST, solvers=2, parameters=1, increments=2, metrics=4, by_mode=8,
                 goals=7, paired=5, redraw=2, changes=1)
    for name, count in sizes.items():
        assert len(frames[name]) == REPS*count and (frames[name].groupby("r").size()==count).all()
    for name, keys in (("metrics", ["method"]), ("by_mode", ["method", "mode"]), ("goals", ["goal"]),
                       ("redraw", ["method"]), ("increments", ["mode"])):
        frames[name+"_mean"] = frames[name].drop(columns="r").groupby(keys, sort=False).mean().reset_index()
    decisions = []
    for name, group in frames["paired"].groupby("comparison", sort=False):
        delta = group.set_index("r").delta
        assert list(delta.index)==list(range(REPS))
        pos, neg = direction(delta), direction(-delta)
        decisions.append(dict(comparison=name, left=group.left.mean(), right=group.right.mean(), **pos,
                              removed_reverse_r=neg["removed_r"], reverse_without_max=neg["without_max"],
                              stable_worse=neg["stable"]))
    frames["summary"] = pd.DataFrame(decisions)
    for k, frame in frames.items():
        frame.to_csv(OUT / (k+".csv"), index=False)
    write_json("truth.json", {k: v.tolist() if isinstance(v, np.ndarray) else v
                              for k, v in dict(**ref, x0_cov=covs).items()})
    print(frames["summary"].to_string(index=False))
    return frames


def verify():
    """Independent scalar replay from compact data and two response tables. No fitting."""
    def read(name):
        with (OUT / (name+".csv")).open() as stream:
            return list(csv.DictReader(stream))

    def pick(values):
        return next(i for i, v in enumerate(values) if v <= min(values)+1e-9)

    def gaussian_cost(delta, sigma):
        z = delta/sigma
        return sigma*(math.sqrt(2/math.pi)*math.exp(-z*z/2)+z*math.erf(z/math.sqrt(2)))

    ref = json.loads((OUT / "truth.json").read_text())
    truth_tau = ref["tau"]
    fitted = {(int(x["r"]), x["mode"]): [float(x[j]) for j in "ABCD"] for x in read("increments")}
    pairs = {(int(x["r"]), x["comparison"]): x for x in read("paired")}
    metrics = {(int(x["r"]), x["method"]): x for x in read("metrics")}
    compact = read("compact")
    assert len(compact)==5120 and len(fitted)==40
    results = []
    for r in range(20):
        learned = [fitted[r, mode] for mode in ("weak", "strong")]
        stats = defaultdict(list)
        counts = [0, 0]
        for i, row in enumerate(compact[256*r:256*(r+1)]):
            assert (int(row["r"]), int(row["origin"])) == (r, i)
            mode = int(row["strong"])
            counts[mode] += 1
            tau = truth_tau[mode]
            realized = [abs(d-3.5) for d in tau]
            stats["fixed"].append(realized[1]-min(realized))
            for rule in ("X", "H", "X_star", "H_star"):
                p = float(row["p_"+rule])
                assert 0 <= p <= 1
                low, high = truth_tau if rule.endswith("_star") else learned
                means = [a+p*(b-a) for a,b in zip(low, high)]
                risk = [math.fsum([(1-p)*abs(a-3.5), p*abs(b-3.5)]) for a,b in zip(low, high)]
                j = pick(risk)
                assert "ABCD"[j] == row["choice_"+rule]
                stats["L_"+rule].append(realized[j]-min(realized))
                e = [v-t for v,t in zip(means, tau)]
                stats["ms_"+rule].append(math.fsum((v-a)**2 for j,v in enumerate(e) for a in e[:j])/16)
                if rule.endswith("_star"):
                    continue
                assert all(abs(v-float(row[rule+"_"+a])) <= 1e-9 for v,a in zip(means, "ABCD"))
                offset = float(row["center"])-math.fsum(means)/4
                for goal in range(0, 31, 5):
                    action = pick([abs(offset+v-goal) for v in means])
                    costs = [gaussian_cost(float(row["mu_A"])+v-goal, ref["sigma"]) for v in tau]
                    stats["abs_"+rule].append(costs[action]-min(costs))
        assert counts==[128,128]
        avg = {k: math.fsum(v)/len(v) for k,v in stats.items()}
        errors = []
        for rule in ("X", "H", "X_star", "H_star"):
            avg["R_"+rule] = math.sqrt(avg.pop("ms_"+rule))
            for name, key in (("R_act", "R_"), ("L_inc", "L_")):
                errors.append(abs(avg[key+rule]-float(metrics[r, rule][name])))
        for key, left, right in (("primary", "L_X", "L_H"), ("oracle", "L_X_star", "L_H_star"),
                                 ("response", "R_X", "R_H"), ("fixed", "fixed", "L_H"),
                                 ("absolute", "abs_X", "abs_H")):
            pair = pairs[r, key]
            delta = avg[left]-avg[right]
            avg["delta_"+key] = delta
            errors.extend([abs(avg[left]-float(pair["left"])), abs(avg[right]-float(pair["right"])),
                           abs(delta-float(pair["delta"]))])
            if key in ("primary", "response"):
                avg["diff_"+key] = errors[-1]
        assert all(v <= 1e-9 for v in errors)
        results.append(dict(r=r, **avg, max_diff=max(errors)))
    frame = pd.DataFrame(results)
    frame.to_csv(OUT / "verified.csv", index=False)
    print("Independent replay, maximum absolute differences:",
          frame[["diff_primary", "diff_response", "max_diff"]].max().to_dict())


def plot(frames, ref):
    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    fig = Figure(figsize=(15, 5.1), layout="constrained")
    ax, bx, cx = fig.subplots(1, 3)
    colors = ["#235e91", "#d06a2e"]
    for j, label in enumerate(("弱档", "强档")):
        x = np.arange(4)+(j-.5)*.34
        bars = ax.bar(x, ref["tau"][j], color=colors[j], label=label, width=.32)
        ax.bar_label(bars, labels=["", *[f"{v:.2f}" for v in ref["tau"][j, 1:]]],
                     fontsize=9, label_type="center", color="white")
    ax.text(0, .18, "0.00", ha="center", fontsize=9)
    ax.axhline(Q, ls="--", color="#333b45", label="目标 3.5°")
    ax.set_xticks(range(4), list(LABELS))
    ax.set_ylim(0, 10.4)
    ax.set_ylabel("相对 A 的航向增量 (°)", fontproperties=font)
    ax.legend(prop=font, frameon=False, loc="upper left")

    data = frames["compact"]
    for j, label in enumerate(("真弱档", "真强档")):
        series = data.loc[data.strong==j, ["p_"+name for name in RULES]]
        x = np.arange(4)+(j-.5)*.33
        bx.vlines(x, series.quantile(.1), series.quantile(.9), lw=5, color=colors[j], alpha=.4)
        bx.scatter(x, series.mean(), color=colors[j], label=label, s=52, zorder=4)
    bx.axhline(ref["threshold"], color="#333b45", ls="--", lw=1.3, label="理论选择分界")
    bx.set_ylim(-.01, 1.16)
    bx.set_yticks(np.linspace(0, 1, 6))
    bx.set_xticks(range(4), ["X", "H", "X★", "H★"], fontproperties=font)
    bx.set_ylabel("强档概率，点为均值，线为第 10 至 90 百分位", fontproperties=font)
    bx.legend(prop=font, loc="upper center", ncol=3, frameon=False, columnspacing=.8,
              handlelength=1.5, handletextpad=.4)

    loss = frames["metrics"].pivot(index="r", columns="method", values="L_inc")[list(RULES)]
    loss["B"] = ref["fixed_loss"]
    cx.plot(np.arange(5), loss.values.T, lw=.85, color="#96a6b3", alpha=.37)
    cx.scatter(np.arange(5), loss.mean(), c=["#235e91","#008476"]*2+["#505961"], s=60, zorder=3)
    for j, v in enumerate(loss.mean()):
        cx.annotate(f"{v:.4f}", (j, v), xytext=(0, 10 if j in (0,2,4) else -24),
                    textcoords="offset points", ha="center", fontsize=10,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1.))
    cx.set_xticks(range(5), ["X", "H", "X★", "H★", "固定 B"], fontproperties=font)
    cx.set_ylabel("增量任务平均选错损失 (°)", fontproperties=font)
    cx.margins(x=.11, y=.23)
    for panel, title in zip((ax,bx,cx), ("两档下的真实响应", "仅当前 X 与一秒历史 H", "同一起点的选择代价")):
        panel.set_title(title, fontproperties=font, fontsize=14, pad=14, loc="left")
        panel.set_axisbelow(True)
        panel.grid(axis="y", alpha=.2)
        panel.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT / "gain.png", dpi=155)


def config():
    revision = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", "e15_gain.py"],
                                       cwd=OUT.parent, text=True).strip()
    return dict(baseline="f440c43", protocol="c4e9db4", code=revision,
                command="OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/fwav00-mpl "
                        "/home/zn/anaconda3/envs/flap-train-gpu/bin/python fwav00/e15_gain.py",
                verify_argument="--verify", numpy=np.__version__, scipy=scipy.__version__,
                rng="NumPy PCG64", seed_sequence=[SEED, "r", "stream"], r=list(range(REPS)),
                streams=["train", "evaluation", "audit"], order=[
                    "C order: integers(2,size=512), normal(512,23), normal(512,41)",
                    "permutation of 128 zeros then 128 ones, normal(256,23), normal(256,10,3)",
                    "normal(256,3) for two mode offsets and one common offset"],
                layout="23: z1,z2,z3,5*(zu,zd,zphi,zomega). 41: intent,10 exploration,10*(zd,zphi,zomega).",
                dt=DT, c=C, prefix_steps=P, future_steps=T, prior=[.5,.5], gains=GAINS.tolist(),
                prefix="sqrt(12)*z1,c*phi+3*z2,z3; u=3*zu", d_next=".85*d+sqrt(1-.85**2)*zd",
                phi_next=".6*phi+b*u+1.2*d_next+.9*zphi", omega_next=".55*omega+.45*c*phi_next+2*zomega",
                nominal_gain=.40, feedback="m+3*zu-.8*(phi-phi_nom)-.35*(omega-omega_nom), m=8+5*zm",
                plans=dict(zip(LABELS,ACTIONS.tolist())), target=Q, goals=GOALS.tolist(), tolerance=TOL,
                solver="SciPy L-BFGS-B with analytic gradient, minimum successful train NLL",
                starts=STARTS, bounds=BOUNDS, options=OPTIONS, parameter_order=NAMES,
                rate="no intercept pooled OLS; xi variance = residual MSE",
                primary="L_inc(X)-L_inc(H); mean and leave-max-out mean > tol, at least 16 positives; symmetric")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Independently score serialized E15 predictions only")
    if parser.parse_args().verify:
        verify()
        return
    OUT.mkdir(exist_ok=True)
    write_json("config.json", config())
    ref = truth()
    tables = defaultdict(list)
    for r in range(REPS):
        covs = repeat(r, tables, ref)
        print(f"r={r:02d}, selected train NLL {tables['parameters'][-1]['NLL']:.7f}", flush=True)
    frames = save(tables, ref, covs)
    verify()
    plot(frames, ref)


if __name__ == "__main__":
    main()
