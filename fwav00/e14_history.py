"""E14. Finite causal histories in a synthetic closed-loop identification task."""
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
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties

import e13_control as base
from e13_control import (ACTIONS, C, DT, GOALS, K, N, REPS, T, TEST, TOL,
                         check, choose, cost, design, distances, excitation, rmse)

OUT = Path(__file__).resolve().parent / "diagnostics_e14"
SEED = 140014
CONDITIONS = {.85: ("F", "P", "I"), 0.: ("F",)}
VISIBLE = {"current": 0, "H1": 1, "H5": 5}
METHODS = ("full", *VISIBLE, "segment")
LABELS = "ABCD"


def draws(r):
    def stream(j):
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, r, j])))

    sets = {}
    for j, split in enumerate(("train", "log")):
        rng = stream(j)
        prefix_z = rng.standard_normal((N, 23))
        individual = rng.standard_normal((N*K, 42))
        sets[split] = np.column_stack((prefix_z.repeat(K, axis=0), individual))
    return sets, stream(2).standard_normal((TEST, 23)), stream(3).standard_normal((TEST, 43))


def advance(s, u, z, rho):
    phi, omega, d = s.T
    d1 = rho*d + np.sqrt(1-rho**2)*z[:, 0]
    phi1 = .60*phi + .40*u + 1.5*(.80*d1 + .60*z[:, 1])
    omega1 = .55*omega + .45*C*phi1 + 2*z[:, 2]
    return np.column_stack((phi1, omega1, d1))


def prefix(w, rho):
    phi = np.sqrt(12)*w[:, 0]
    s = np.column_stack((phi, C*phi + 3*w[:, 1], w[:, 2]))
    parts = []
    for block in w[:, 3:].reshape(-1, 5, 4).transpose(1, 0, 2):
        u = 3*block[:, 0]
        parts.extend([s[:, :2], u])
        s = advance(s, u, block[:, 1:], rho)
    return np.column_stack([*parts, s[:, :2]]), s[:, 2]


def history(H, length):
    return H[:, -(2+3*length):]


@dataclass(frozen=True)
class Posterior:
    G: np.ndarray
    g: np.ndarray
    k: np.ndarray
    v: float

    def mean(self, H):
        return H[:, -len(self.k):] @ self.k


def posteriors(rho):
    H, d = prefix(np.vstack((np.zeros(23), np.eye(23))), rho)
    check(H[0], 0.)
    check(d[0], 0.)
    g = d[1:] - d[0]
    check(g @ g, 1.)
    result = {}
    for length in VISIBLE.values():
        G = history(H[1:]-H[0], length).T
        assert np.linalg.matrix_rank(G) == len(G)
        k = np.linalg.solve(G @ G.T, G @ g)
        v = g @ g - g @ G.T @ k
        residual = g - k @ G
        check(G @ residual, 0.)
        check(v, residual @ residual)
        result[length] = Posterior(G, g, k, v)
    assert result[5].v > 0 and (np.diff([p.v for p in result.values()]) <= TOL).all()
    return result


@dataclass(frozen=True)
class Log:
    H: np.ndarray  # visible prefix, ending at x0
    s: np.ndarray  # phi, omega, d from 0 to 10
    u: np.ndarray

    @property
    def y(self):
        return DT*self.s[:, 1:, 1].sum(axis=1)


def simulate(H, d0, z, rho, *, plan=None, controller=None):
    """Open loop with fixed plan, or F with intention and exploration sources."""
    assert (plan is None) != (controller is None)
    s = np.empty((len(H), T+1, 3))
    s[:, 0] = np.column_stack((H[:, -2:], d0))
    if controller is not None:
        m = 8 + 5*controller[:, 0]
        nominal = s[:, 0].copy()
        nominal[:, 2] = 0.
        plan = np.empty((len(H), T))
    for t in range(T):
        if controller is not None:
            err = s[:, t, :2] - nominal[:, :2]
            plan[:, t] = m + 3*controller[:, 1+t] - .80*err[:, 0] - .35*err[:, 1]
            nominal = advance(nominal, m, np.zeros_like(nominal), rho)
        s[:, t+1] = advance(s[:, t], plan[:, t], z[:, t], rho)
    return Log(H, s, plan)


def feedback(w, rho, post):
    H, _ = prefix(w[:, :23], rho)
    d0 = post.mean(H) + np.sqrt(post.v)*w[:, 23]
    z = w[:, 35:].reshape(-1, T, 3)
    f = simulate(H, d0, z, rho, controller=w[:, 24:35])
    check(f.u[:, 0], 8 + 5*w[:, 24] + 3*w[:, 25])
    return f, z


def collect(w, r, split, rho, post, tables):
    f, z = feedback(w, rho, post)
    H, d0 = f.H, f.s[:, 0, 2]
    check(H, w[:, :23] @ post.G.T)
    check((d0-post.mean(H))/np.sqrt(post.v), w[:, 23])
    check(H, H[::K].repeat(K, axis=0))
    logs = {"F": f}
    grouped = f.u.reshape(N, K, T)
    if rho != 0:
        i = np.arange(N*K)[:, None]
        t = np.arange(T)
        donors = (i//K)*K + (i+1+t) % K
        assert (donors//K == i//K).all() and (donors != i).all()
        assert (np.diff(np.sort(donors, axis=1), axis=1) > 0).all()
        p = donors[:, 0]
        logs["P"] = simulate(H, d0, z, rho, plan=f.u[p])
        logs["I"] = simulate(H, d0, z, rho, plan=f.u[donors, t])
        # Independent within-prefix permutations certify the joint multiset for P.
        np.testing.assert_array_equal(H[p], H)
        np.testing.assert_array_equal(logs["P"].u.reshape(N, K, T), np.roll(grouped, -1, axis=1))
        np.testing.assert_array_equal(logs["I"].u[:, 0], logs["P"].u[:, 0])
        for j in range(T):
            np.testing.assert_array_equal(logs["I"].u[:, j].reshape(N, K),
                                          np.roll(grouped[:, :, j], -1-j, axis=1))
    coverage = {}
    for group, log in logs.items():
        np.testing.assert_array_equal(log.s[:, 0], f.s[:, 0])
        np.testing.assert_array_equal(np.sort(log.u.reshape(N, K, T), axis=1), np.sort(grouped, axis=1))
        phi, omega, d = log.s.transpose(2, 0, 1)
        check((d[:, 1:]-rho*d[:, :-1])/np.sqrt(1-rho**2), z[:, :, 0])
        check((phi[:, 1:]-.6*phi[:, :-1]-.4*log.u-1.2*d[:, 1:])/.9, z[:, :, 1])
        check((omega[:, 1:]-.55*omega[:, :-1]-.45*C*phi[:, 1:])/2, z[:, :, 2])
        key = dict(r=r, rho=rho, group=group)
        tables["excitation"].append(dict(**key, split=split, **excitation(log)))
        if split == "train":
            coverage[group] = distances(log.u)
            tables["coverage"].append(dict(**key, **coverage[group]))
    if "P" in coverage:
        for field in coverage["P"]:
            check(coverage["P"][field], coverage["F"][field])
    return logs


# Estimation uses only the indicated state/history, actions and labels.
def features(log, method):
    if method == "segment":
        return design(log.H[:, -2:], log.u), log.y[:, None]
    if method == "full":
        states = log.s[:, :-1]
        target = log.s[:, 1:]
    else:
        length = VISIBLE[method]
        triples = np.dstack((log.s[:, :-1, :2], log.u)).reshape(len(log.u), -1)
        tape = np.column_stack((log.H[:, :-2], triples))
        states = np.stack([tape[:, 3*(5+t-length):3*(5+t)+2] for t in range(T)], axis=1)
        check(states[:, 0], history(log.H, length))
        check(states[:, :, -2:], log.s[:, :-1, :2])
        if length:
            check(states[:, 1:, -3], log.u[:, :-1])
            check(states[:, 1:, :-2], np.dstack((states[:, :-1, 3:], log.u[:, :-1])))
        target = log.s[:, 1:, :2]
    return (design(states.reshape(-1, states.shape[2]), log.u.ravel()),
            target.reshape(-1, target.shape[2]))


@dataclass(frozen=True)
class Model:
    method: str
    beta: np.ndarray
    rank: int
    cond: float

    def inputs(self, H, d0):
        if self.method == "full":
            return np.column_stack((H[:, -2:], d0))
        return history(H, VISIBLE.get(self.method, 0))

    def predict(self, state, u):
        if self.method == "segment":
            return (design(state, u) @ self.beta).ravel()
        y = np.zeros(len(state))
        for t in range(T):
            nxt = design(state, u[:, t]) @ self.beta
            y += DT*nxt[:, 1]
            if self.method in ("H1", "H5"):
                state = np.column_stack((state[:, 3:], u[:, t], nxt))
            else:
                state = nxt
        return y

    def replay(self, log):
        return self.predict(self.inputs(log.H, log.s[:, 0, 2]), log.u)

    def candidates(self, H, d0):
        initial = self.inputs(H, d0).repeat(4, axis=0)
        return self.predict(initial, np.tile(ACTIONS, (len(H), 1))).reshape(-1, 4)

    def response(self):
        plan = np.full((T+1, T), 8.)
        plan[1:] += np.eye(T)
        y = self.predict(self.inputs(np.zeros((T+1, 17)), np.zeros(T+1)), plan)
        return y[1:]-y[0]


def fit(method, X, target):
    assert X.dtype == target.dtype == np.float64
    beta, _, rank, singular = np.linalg.lstsq(X, target, rcond=None)
    if rank != X.shape[1]:
        raise ValueError(f"{method}: rank {rank}/{X.shape[1]}")
    return Model(method, beta, int(rank), singular[0]/singular[-1])


def record_fit(tables, key, model):
    m = model.method
    states = ["phi", "omega"]
    if m == "full":
        states.append("d")
    lagged = [f"{name}_{j}" for j in range(-VISIBLE.get(m, 0), 0) for name in ("phi", "omega", "u")]
    terms = ["intercept", *lagged, *states] + ([f"u{t}" for t in range(T)] if m == "segment" else ["u"])
    targets = ["Y"] if m == "segment" else [s+"_next" for s in states]
    assert model.beta.shape == (len(terms), len(targets))
    for term, row in zip(terms, model.beta):
        for target, val in zip(targets, row):
            tables["coefficients"].append(dict(**key, method=m, rank=model.rank, cond=model.cond,
                                               term=term, target=target, value=val))


def population(rho, post, h, tables):
    w = np.vstack((np.zeros(65), np.eye(65)))
    f, _ = feedback(w, rho, post)
    check(f.u[0], 8.)
    for j in range(3):
        check(np.triu((f.u[36+j::3]-f.u[0]).T), 0.)

    def stack(a):
        blocks = a.reshape(66, T, -1)
        return np.concatenate((blocks[:1], blocks[1:]-blocks[:1])).reshape(660, -1)

    for method in METHODS[:-1]:
        X, target = features(f, method)
        model = fit(method, stack(X), stack(target))
        record_fit(tables, dict(r="population", rho=rho, group="F"), model)
        response = model.response()
        if method == "full" or rho == 0:
            check(response, h)
        delta = ACTIONS @ (response-h)
        R = rmse(delta-delta.mean())
        check(R, .5*np.hypot(delta[1]-delta[0], delta[2]-delta[0]))
        tables["population"].append(dict(rho=rho, method=method, R_act=R,
                                         **{f"h{t}": v for t, v in enumerate(response)}))


# Truth and scoring use the open-loop simulator only after predictions are fixed.
@dataclass(frozen=True)
class Truth:
    a: np.ndarray
    b: float
    h: np.ndarray
    n: np.ndarray
    sigma: float

    def mean(self, H, d):
        return (H[:, -2:] @ self.a + self.b*d)[:, None] + ACTIONS @ self.h


def open_loop(w, rho):
    return simulate(w[:, :2], w[:, 2], w[:, 13:].reshape(-1, T, 3), rho, plan=w[:, 3:13])


def truth_for(rho):
    y = open_loop(np.vstack((np.zeros(43), np.eye(43))), rho).y
    check(y[0], 0.)
    a, b, h, n = y[1:3], y[3], y[4:14], y[14:]
    # E13 deterministic impulse response, without reading any prior artifacts.
    check(h, base.execute(np.zeros((T, 2)), np.eye(T), np.zeros((T, T, 2))).y)
    check(a, base.execute(np.eye(2), np.zeros((2, T)), np.zeros((2, T, 2))).y)
    if rho == 0:
        check(b, 0.)
    return Truth(a, b, h, n, np.linalg.norm(n))


def references(H, d, w, audit, rho, posts, truth, models, locked):
    check(open_loop(audit, rho).y, audit[:, :2] @ truth.a + audit[:, 2]*truth.b +
          audit[:, 3:13] @ truth.h + audit[:, 13:] @ truth.n)
    for length, p in posts.items():
        check(history(H, length), w @ p.G.T)
        check(d, w @ p.g)
    repeat_H, repeat_d = H.repeat(4, axis=0), d.repeat(4)
    plan = np.tile(ACTIONS, (len(H), 1))
    noise = audit[:, 13:].reshape(-1, T, 3).repeat(4, axis=0)
    zero = simulate(repeat_H, repeat_d, np.zeros_like(noise), rho, plan=plan)
    noisy = simulate(repeat_H, repeat_d, noise, rho, plan=plan)
    mu = truth.mean(H, d)
    check(zero.y.reshape(-1, 4), mu)
    y = noisy.y.reshape(-1, 4)
    check(y, mu + (audit[:, 13:] @ truth.n)[:, None])
    check(y-y[:, :1], mu-mu[:, :1])
    check(mu[:, 1]-mu[:, 0], mu[:, 3]-mu[:, 2])
    check(mu[:, 2]-mu[:, 0], mu[:, 3]-mu[:, 1])
    for key, model in models.items():
        check(model.replay(noisy).reshape(-1, 4), locked[key])
    noise.fill(np.nan)
    noisy.s[:, 1:] = np.nan
    for key, model in models.items():
        check(model.replay(noisy).reshape(-1, 4), locked[key])
    noisy.s[:, 0, 2] = np.nan
    for key, model in models.items():
        if model.method != "full":
            check(model.replay(noisy).reshape(-1, 4), locked[key])
    result = {"full": (mu, truth.sigma)}
    for length, p in posts.items():
        result[length] = (truth.mean(H, p.mean(H)), np.sqrt(truth.sigma**2 + truth.b**2*p.v))
        check(result[length][0]-mu, np.broadcast_to((truth.b*(p.mean(H)-d))[:, None], mu.shape))
    return result


def contrast(pred, mu, mu_info, response, h):
    errors = pred-mu
    center = errors.mean(axis=1, keepdims=True)
    act = rmse(errors-center)
    info = pred-mu_info
    check(rmse(info-info.mean(axis=1, keepdims=True)), act)
    check(rmse(errors)**2, act**2 + rmse(center)**2)
    check(rmse(info)**2, act**2 + rmse(info.mean(axis=1))**2)
    check(pred-pred[:, :1], np.broadcast_to((ACTIONS-ACTIONS[0]) @ response, pred.shape))
    first, continuation = 8*(response[0]-h[0]), 8*(response[1:3]-h[1:3]).sum()
    check(act, .5*np.hypot(first, continuation))
    cb = pred[0, 2]-pred[0, 1]
    check(cb-(mu[0, 2]-mu[0, 1]), continuation-first)
    return dict(R_act=act, R_center=rmse(center), RMSE=rmse(errors),
                center_info=rmse(info.mean(axis=1)), BA_DC_error=first,
                CA_DB_error=continuation, CB_error=continuation-first, CB=cb, CB_flip=int(cb < -TOL))


def lookup(costs, actions):
    return np.take_along_axis(costs, actions[..., None], axis=2)[..., 0]


def decisions(pred, full, info, key, tables):
    selected = choose(pred)
    opt_full, opt_info = choose(full[0]), choose(info[0])
    rows = {}

    def add(name, values):
        rows[name] = values

    for label, (mu, sigma), optimal in (("full", full, opt_full), ("info", info, opt_info)):
        costs = cost(mu, sigma)
        best = costs.min(axis=2)
        check(lookup(costs, optimal)-best, 0.)
        chosen = lookup(costs, selected)
        assert (chosen >= best).all()
        add("L_"+label, chosen-best)
        add("best_"+label, best)
        add("cost_"+label, chosen)
        if label == "full":
            add("L_limited", lookup(costs, opt_info)-best)
    for name, choices in (("selected", selected), ("opt_full", opt_full), ("opt_info", opt_info)):
        for j, action in enumerate(LABELS):
            add(name+"_"+action, choices == j)
    by_goal = {k: v.mean(axis=0) for k, v in rows.items()}
    for j, goal in enumerate(GOALS):
        tables["goals"].append(dict(**key, goal=goal, **{k: v[j] for k, v in by_goal.items()}))
    return {k: v.mean(axis=1).mean() for k, v in rows.items()}


def run_condition(r, sets, w, audit, rho, posts, truth, tables):
    train, logs = [collect(sets[split], r, split, rho, posts[5], tables) for split in ("train", "log")]
    H, d = prefix(w, rho)
    models = {}
    for group in CONDITIONS[rho]:
        for method in METHODS:
            X, target = features(train[group], method)
            assert len(X) == len(target) == N*K*(1 if method == "segment" else T)
            model = fit(method, X, target)
            models[group, method] = model
            record_fit(tables, dict(r=r, rho=rho, group=group), model)
    locked = {key: model.candidates(H, d) for key, model in models.items()}
    for pred in locked.values():
        pred.setflags(write=False)
    refs = references(H, d, w, audit, rho, posts, truth, models, locked)
    if rho == .85:
        compact = pd.DataFrame(dict(r=r, origin=np.arange(TEST), sigma=truth.sigma))
        for name, values in [("mu", refs["full"][0]), ("current", locked["F", "current"]),
                             ("H5", locked["F", "H5"])]:
            compact[[name+"_"+a for a in LABELS]] = values
        tables["compact"].append(compact)

    results = {}
    for (group, method), model in models.items():
        key = dict(r=r, rho=rho, group=group, method=method)
        info = refs["full" if method == "full" else VISIBLE.get(method, 0)]
        pred = locked[group, method]
        response = model.response()
        tables["response"].append(dict(**key, **{f"h{t}": v for t, v in enumerate(response)}))
        own = rmse(model.replay(logs[group])-logs[group].y)
        common = rmse(model.replay(logs["F"])-logs["F"].y)
        row = dict(**key, rank=model.rank, cond=model.cond, own_log=own, F_log=common,
                   **contrast(pred, refs["full"][0], info[0], response, truth.h),
                   **decisions(pred, refs["full"], info, key, tables))
        tables["metrics"].append(row)
        if group == "F":
            results[method] = row
    for short, long in (("current", "H1"), ("H1", "H5"), ("current", "H5")):
        a, b = results[short], results[long]
        dl, dr, dc = [a[name]-b[name] for name in ("F_log", "R_act", "L_full")]
        tables["paired"].append(dict(r=r, rho=rho, short=short, long=long,
                                     R_short=a["R_act"], R_long=b["R_act"], delta_R=dr,
                                     L_short=a["L_full"], L_long=b["L_full"], delta_L=dc,
                                     delta_log=dl, log_better=int(dl > TOL),
                                     reverse_R=int(dl > TOL and dr < -TOL),
                                     reverse_L=int(dl > TOL and dc < -TOL)))


def direction(delta):
    # Series indexed by repeat number, including ties within the zero tolerance.
    largest = delta.index[delta >= delta.max()-TOL].min()
    trim = delta.drop(largest).mean()
    n_pos = int((delta > TOL).sum())
    return dict(mean=delta.mean(), sample_sd=delta.std(ddof=1), positive=n_pos,
                tied=int((delta.abs() <= TOL).sum()), negative=int((delta < -TOL).sum()),
                removed_r=int(largest), removed_value=delta.loc[largest], without_max=trim,
                stable=bool(delta.mean() > TOL and trim > TOL and n_pos >= 16))


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def save(tables):
    frames = {k: pd.concat(v, ignore_index=True) if k == "compact" else pd.DataFrame(v)
              for k, v in tables.items()}
    assert len(frames["compact"]) == TEST*REPS
    assert len(frames["metrics"]) == 400 and len(frames["population"]) == 8
    assert len(frames["goals"]) == 400*len(GOALS)
    assert frames["coefficients"].groupby(["r", "rho", "group", "method"]).ngroups == 408
    keys = ["rho", "group", "method"]
    for name in ("metrics", "response", "goals"):
        fields = keys + (["goal"] if name == "goals" else [])
        grouped = frames[name].drop(columns="r").groupby(fields, sort=False)
        assert (grouped.size() == REPS).all()
        means = grouped.mean()
        if name == "metrics":
            means["CB_flip"] = grouped.CB_flip.sum()
        if name == "response":
            means = means.join(grouped.std().add_suffix("_sd"))
        frames[name+"_mean"] = means.reset_index()
    pairs = frames["paired"]
    frames["reversals"] = pairs.groupby(["rho", "short", "long"], sort=False).agg(
        {**{k: "mean" for k in ("delta_R", "delta_L", "delta_log")},
         **{k: "sum" for k in ("log_better", "reverse_R", "reverse_L")}}).reset_index()
    primary = pairs.query("rho == 0.85 and short == 'current' and long == 'H5'").set_index("r")
    assert list(primary.index) == list(range(REPS))
    summary = {}
    for metric in ("R", "L"):
        delta = primary["delta_"+metric]
        summary[metric] = dict(current=primary[metric+"_short"].mean(),
                               H5=primary[metric+"_long"].mean(),
                               improvement=direction(delta), worsening=direction(-delta))
    for name, frame in frames.items():
        frame.to_csv(OUT / (name+".csv"), index=False)
    write_json("summary.json", summary)
    print(json.dumps(summary, indent=2))
    return frames


def verify():
    """Recompute the main comparison from serialized means using scalar arithmetic."""
    totals = defaultdict(list)
    with (OUT / "compact.csv").open() as source:
        for idx, row in enumerate(csv.DictReader(source)):
            r = int(row["r"])
            assert (r, int(row["origin"])) == divmod(idx, 256)
            mu = [float(row["mu_"+a]) for a in "ABCD"]
            s = float(row["sigma"])
            assert s > 0
            for method in ("current", "H5"):
                pred = [float(row[method+"_"+a]) for a in "ABCD"]
                errors = [p-y for p, y in zip(pred, mu)]
                # Pairwise identity for variance across the four alternatives.
                ms = sum((a-b)**2 for i, a in enumerate(errors) for b in errors[:i])/16
                losses = []
                for goal in range(0, 31, 5):
                    dist = [abs(p-goal) for p in pred]
                    action = next(i for i, x in enumerate(dist) if x <= min(dist)+1e-9)
                    costs = []
                    for y in mu:
                        z = (y-goal)/s
                        costs.append(s*(math.sqrt(2/math.pi)*math.exp(-z*z/2)
                                        + z*math.erf(z/math.sqrt(2))))
                    losses.append(costs[action]-min(costs))
                totals[r, method].append((ms, math.fsum(losses)/7))
    assert len(totals) == 40 and all(len(v) == 256 for v in totals.values())
    with (OUT / "paired.csv").open() as source:
        rows = [x for x in csv.DictReader(source) if float(x["rho"]) == .85
                and x["short"] == "current" and x["long"] == "H5"]
    assert len(rows) == 20
    result = []
    for r, row in enumerate(rows):
        assert r == int(row["r"])
        values = {}
        for name, method in (("short", "current"), ("long", "H5")):
            ms, losses = zip(*totals[r, method])
            values["R_"+name] = math.sqrt(math.fsum(ms)/256)
            values["L_"+name] = math.fsum(losses)/256
        for field in ("R", "L"):
            values["delta_"+field] = values[field+"_short"]-values[field+"_long"]
        errors = {k: abs(v-float(row[k])) for k, v in values.items()}
        assert all(v <= 1e-9 for v in errors.values())
        result.append(dict(r=r, **values, abs_diff_R=errors["delta_R"],
                           abs_diff_L=errors["delta_L"], max_abs_diff=max(errors.values())))
    frame = pd.DataFrame(result)
    frame.to_csv(OUT / "verified.csv", index=False)
    print("Independent maximum absolute errors:", frame.max(numeric_only=True).iloc[-3:].to_dict())


def plot(frames):
    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    fig = Figure(figsize=(15, 7.4), layout="constrained")
    axes = fig.subplots(2, 4)
    methods = list(VISIBLE)
    colors = ["#45618b", "#cc7125", "#008577"]
    for row, rho in enumerate(CONDITIONS):
        obs = frames["metrics"].query("rho == @rho and group == 'F' and method in @methods")
        pop = frames["population"].query("rho == @rho").set_index("method")
        for col, (field, title) in enumerate([("R_act", "动作差误差   R_act"),
                                               ("R_center", "共同偏移   R_center"),
                                               ("L_full", "完整初态评分   L_full"),
                                               ("L_info", "同信息评分   L_info")]):
            ax = axes[row, col]
            values = obs.pivot(index="r", columns="method", values=field)[methods]
            ax.plot(range(3), values.to_numpy().T, lw=.8, color="#8095a5", alpha=.32)
            ax.scatter(range(3), values.mean(), c=colors, s=56, zorder=3)
            if col == 0:
                ax.scatter(range(3), pop.loc[methods, field], marker="x", s=68,
                           lw=2, zorder=4, color="#132632")
                ax.set_ylabel(("持续扰动   ρ = 0.85" if row == 0 else "白噪声   ρ = 0") + "    (°)",
                              fontproperties=font, fontsize=12)
            if row == 0:
                ax.set_title(title+"  (°)", fontproperties=font, fontsize=13, pad=13)
            ax.set_xticks(range(3), ["当前", "0.2 s", "1 s"], fontproperties=font)
            ax.set_xlim(-.36, 2.36)
            ax.set_ylim(bottom=0)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.22)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("F 闭环训练   |   灰线连接同一次重复，彩点为 20 次均值，叉号为总体解",
                 fontproperties=font, fontsize=15)
    fig.savefig(OUT / "history.png", dpi=155)


def config():
    root = Path(__file__).resolve().parent
    revision = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", "e14_history.py"],
                                       cwd=root, text=True).strip()
    return dict(baseline="f69dbd8", protocol="4ab7dd0", code=revision,
                command="OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/fwav00-mpl "
                        "/home/zn/anaconda3/envs/flap-train-gpu/bin/python fwav00/e14_history.py",
                rng="NumPy PCG64", numpy=np.__version__, seed_sequence=[SEED, "r", "stream"],
                r=list(range(REPS)), streams=["train", "log", "intervention", "truth_check"],
                layout="C-order normal draws. Train and log each draw 32x23 prefixes repeated 16x, "
                       "then 512x42 (d0 redraw, intent, 10 exploration, 10 triples zd,zphi,zomega). "
                       "Intervention 256x23 original prefixes with d0. Check 256x43 (x0,d0,U,10 triples). "
                       "Reuse sources across rho. Prefix: 3 initial, 5 quadruples zu,zd,zphi,zomega.",
                dt_s=DT, steps=T, c=C, groups=CONDITIONS, history_steps=VISIBLE,
                prefix="phi=sqrt(12)*z1, omega=c*phi+3*z2, d=z3, u=3*zu",
                d_next="rho*d + sqrt(1-rho**2)*zd", phi_next=".6*phi+.4*u+1.5*(.8*d_next+.6*zphi)",
                omega_next=".55*omega+.45*c*phi_next+2*zomega", intent="8+5*zm",
                feedback="m+3*zu-.8*(phi-phi_nom)-.35*(omega-omega_nom)",
                P="(i+1)%16", I="(i+1+t)%16", plans=dict(zip(LABELS, ACTIONS.tolist())),
                goals=GOALS.tolist(), tolerance=TOL, ols="float64 lstsq rcond=None with intercept",
                decision="rho=.85 F current minus H5, R_act primary, L_full secondary. "
                         "Mean and mean excluding max > tol, >=16 positives. Also assess negative.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Only recompute from the E14 compact table")
    if parser.parse_args().verify:
        verify()
        return
    OUT.mkdir(exist_ok=True)
    write_json("config.json", config())
    tables = defaultdict(list)
    refs, theory = {}, {}
    for rho in CONDITIONS:
        post, truth = posteriors(rho), truth_for(rho)
        refs[rho] = post, truth
        h = truth.h
        theory[rho] = dict(a=truth.a.tolist(), b=truth.b, h=h.tolist(), n=truth.n.tolist(),
                           sigma=truth.sigma, BA_DC=8*h[0], CA_DB=8*h[1:3].sum(),
                           CB=8*(h[1:3].sum()-h[0]), g=post[5].g.tolist(),
                           posterior={l: dict(rank=len(p.k), k=p.k.tolist(), v=p.v,
                                              sigma=np.sqrt(truth.sigma**2 + truth.b**2*p.v))
                                      for l, p in post.items()})
        population(rho, post[5], h, tables)
    write_json("truth.json", theory)
    for r in range(REPS):
        sets, w, audit = draws(r)
        for rho in CONDITIONS:
            run_condition(r, sets, w, audit, rho, *refs[rho], tables)
        print(f"r={r:02d} complete, {len(tables['metrics'])} sample fits", flush=True)
    frames = save(tables)
    verify()
    plot(frames)


if __name__ == "__main__":
    main()
