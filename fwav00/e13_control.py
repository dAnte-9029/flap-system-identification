"""E13: matched synthetic feedback, persistent replay and independent commands."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from scipy.special import erf

OUT = Path(__file__).resolve().parent / "diagnostics_e13"
T, DT, V = 10, .2, 6.5
C = 9.81 / V
REPS, N, K, TEST = 20, 32, 16, 256
SEED, TOL = 130013, 1e-9
GROUPS = ("I", "P", "F")
METHODS = ("first", "segment", "step")
ACTIONS = np.full((4, T), 8.)
ACTIONS[[1, 3], 0] = 18.
ACTIONS[[0, 2], 0] = 10.
ACTIONS[2:, 1:3] = 16.
GOALS = np.arange(0., 31., 5.)
QUANTILES = {"min": 0, "p01": .01, "p05": .05, "median": .5, "p95": .95, "p99": .99, "max": 1}


def check(x, y):
    np.testing.assert_allclose(x, y, atol=TOL, rtol=0, equal_nan=False)


def rng(r, stream):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, r, stream])))


def initial(random, n):
    phi = random.uniform(-6., 6., n)
    return np.column_stack((phi, C*phi + 3*random.standard_normal(n)))


def sources(random, n):
    # Row layout: intent, exploration[10], roll noise[10], heading-rate noise[10].
    return np.column_stack([random.standard_normal(n)] +
                           [random.standard_normal((n, T)) for _ in range(3)])


def process(random, n):
    return np.stack([random.standard_normal((n, T)) for _ in range(2)], axis=-1)


@dataclass(frozen=True)
class Log:
    x: np.ndarray
    u: np.ndarray

    @property
    def y(self):
        return DT*self.x[:, 1:, 1].sum(axis=1)


def advance(x, u, noise):
    phi = .60*x[:, 0] + .40*u + 1.5*noise[:, 0]
    omega = .55*x[:, 1] + .45*C*phi + 2.*noise[:, 1]
    return np.column_stack((phi, omega))


def execute(x0, u, noise):
    x = np.empty((len(x0), T+1, 2))
    x[:, 0] = x0
    for t in range(T):
        x[:, t+1] = advance(x[:, t], u[:, t], noise[:, t])
    return Log(x, u)


def feedback(x0, z):
    m = 8 + 5*z[:, :1]
    noise = z[:, 11:].reshape(-1, 2, T).transpose(0, 2, 1)
    nominal = execute(x0, np.repeat(m, T, axis=1), np.zeros_like(noise))
    x = np.empty_like(nominal.x)
    x[:, 0] = x0
    u = np.empty((len(x0), T))
    for t in range(T):
        error = x[:, t] - nominal.x[:, t]
        u[:, t] = m[:, 0] + 3*z[:, 1+t] - .80*error[:, 0] - .35*error[:, 1]
        x[:, t+1] = advance(x[:, t], u[:, t], noise[:, t])
    check(u[:, 0], m[:, 0] + 3*z[:, 1])
    return Log(x, u), noise


def quantiles(values):
    return dict(zip(QUANTILES, np.quantile(values, list(QUANTILES.values()))))


def excitation(log):
    u = log.u
    corr = np.diag(np.corrcoef(u.T), k=1)
    return dict(adjacent=np.mean(corr), cond=np.linalg.cond(u),
                centered_cond=np.linalg.cond(u-u.mean(axis=0)),
                **{f"corr{t}_{t+1}": v for t, v in enumerate(corr)},
                **{f"sd{t}": v for t, v in enumerate(u.std(axis=0, ddof=1))})


def distances(u):
    centered = u-u.mean(axis=0)
    design = np.vstack((centered, ACTIONS-u.mean(axis=0)))
    squared = np.sum(design * np.linalg.solve(np.cov(u.T), design.T).T, axis=1)
    d = np.sqrt(squared)
    train = d[:-4]
    row = quantiles(train)
    for name, dist in zip("ABCD", d[-4:]):
        row[name] = dist
        row["cdf_"+name] = np.mean(train <= dist)
    return row


def collect(r, split, x0, z, tables):
    f, noise = feedback(x0, z)
    i = np.arange(N*K)[:, None]
    t = np.arange(T)
    p = (i//K)*K + (i+1) % K
    donors = (i//K)*K + (i+1+t) % K
    assert np.all(p//K == i//K) and np.all(donors//K == i//K)
    assert np.all(p != i) and np.all(donors != i)
    assert np.all(np.diff(np.sort(donors, axis=1), axis=1) > 0)
    logs = {"F": f, "P": execute(x0, f.u[p[:, 0]], noise),
            "I": execute(x0, f.u[donors, t], noise)}
    grouped = f.u.reshape(N, K, T)
    np.testing.assert_array_equal(logs["P"].u.reshape(N, K, T), np.roll(grouped, -1, axis=1))
    np.testing.assert_array_equal(logs["I"].u[:, 0], logs["P"].u[:, 0])
    for j in range(T):
        np.testing.assert_array_equal(logs["I"].u[:, j].reshape(N, K),
                                      np.roll(grouped[:, :, j], -1-j, axis=1))
    np.testing.assert_array_equal(x0, x0[p[:, 0]])
    for group, log in logs.items():
        np.testing.assert_array_equal(log.x[:, 0], x0)
        np.testing.assert_array_equal(np.sort(log.u.reshape(N, K, T), axis=1), np.sort(grouped, axis=1))
        phi, omega = log.x.transpose(2, 0, 1)
        check((phi[:, 1:] - .60*phi[:, :-1] - .40*log.u)/1.5, noise[:, :, 0])
        check((omega[:, 1:] - .55*omega[:, :-1] - .45*C*phi[:, 1:])/2, noise[:, :, 1])
        key = dict(r=r, split=split, group=group)
        tables["excitation"].append(dict(**key, **excitation(log), paired_rows=len(z),
                                         matched_knots=log.u.size, shared_innovations=noise.size))
        if split == "train":
            tables["distance"].append(dict(r=r, group=group, **distances(log.u)))
    return logs


# Only the design, state and logged target are used in estimation.
def design(x, u):
    return np.column_stack((np.ones(len(x)), x, u))


@dataclass(frozen=True)
class Model:
    method: str
    beta: np.ndarray
    rank: int

    def predict(self, x0, u):
        if self.method == "first":
            return design(x0, u[:, 0]) @ self.beta
        if self.method == "segment":
            return design(x0, u) @ self.beta
        x = x0
        y = np.zeros(len(x0))
        for t in range(T):
            x = design(x, u[:, t]) @ self.beta
            y += DT*x[:, 1]
        return y

    def response(self):
        n = 1 if self.method == "first" else T
        u = np.full((n+1, T), 8.)
        u[1:] += np.eye(n, T)
        y = self.predict(np.zeros((n+1, 2)), u)
        return y[1:] - y[0]

    def candidates(self, x0):
        n = 2 if self.method == "first" else 4
        u = np.tile(ACTIONS[:n], (len(x0), 1))
        return self.predict(np.repeat(x0, n, axis=0), u).reshape(len(x0), n)


def fit(log, method):
    if method == "step":
        x = design(log.x[:, :-1].reshape(-1, 2), log.u.ravel())
        y = log.x[:, 1:].reshape(-1, 2)
    else:
        x = design(log.x[:, 0], log.u[:, 0] if method == "first" else log.u)
        y = log.y
    assert x.dtype == y.dtype == np.float64
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1]:
        raise ValueError(f"Unidentifiable {method}, rank {rank}/{x.shape[1]}")
    return Model(method, beta, rank)


# Analytic reference and scoring only. No fitted model receives these quantities.
@dataclass(frozen=True)
class Truth:
    a: np.ndarray
    h: np.ndarray
    B: np.ndarray
    n: np.ndarray
    sigma: float
    segment: dict
    first: dict

    def coefficients(self, group, method):
        if method == "step":
            return np.array([[0., 0.], [.60, .45*C*.60], [0., .55], [.40, .45*C*.40]])
        beta = self.segment[group] if method == "segment" else np.array([self.first[group]])
        return np.r_[8*(self.h.sum()-beta.sum()), self.a, beta]

    def limit(self, group, x0):
        return (x0 @ self.a)[:, None] + 8*self.h.sum() + (ACTIONS-8) @ self.segment[group]


def analytic():
    x = np.zeros((T+3, 2))
    x[1:3] = np.eye(2)
    u = np.zeros((T+3, T))
    u[3:] = np.eye(T)
    y = execute(x, u, np.zeros((len(x), T, 2))).y
    a, h = y[1:3]-y[0], y[3:]-y[0]
    z = np.vstack((np.zeros(31), np.eye(31)))
    f, noise = feedback(np.zeros((len(z), 2)), z)
    check(f.u[0], 8.)
    B = (f.u[1:]-f.u[0]).T
    n = f.y[1:]-f.y[0] - B.T @ h
    check(n[:11], 0.)
    check(n, execute(np.zeros((31, 2)), np.zeros((31, T)), noise[1:]).y)
    # At t the controller cannot respond to innovations at t or later.
    for offset in (11, 21):
        check(np.triu(B[:, offset:offset+T]), 0.)
    check(B[:, 0], 5.)
    check(np.triu(B[:, 1:11]), 3*np.eye(T))
    cov = B @ B.T
    segment = dict(I=h, P=h, F=h + np.linalg.solve(cov, B @ n))
    slope = (cov @ h)[0]/cov[0, 0]
    first = dict(I=h[0], P=slope, F=slope)
    return Truth(a, h, B, n, np.linalg.norm(n), segment, first)


def check_truth(truth, x0, z):
    f, _ = feedback(x0, z)
    check(f.u, 8 + z @ truth.B.T)
    check(f.y, x0 @ truth.a + f.u @ truth.h + z @ truth.n)


def intervention(truth, x0, noise, models, locked):
    x = np.repeat(x0, 4, axis=0)
    u = np.tile(ACTIONS, (len(x0), 1))
    paired = np.repeat(noise, 4, axis=0)
    zero = execute(x, u, np.zeros_like(paired))
    mu = zero.y.reshape(-1, 4)
    check(mu, (x0 @ truth.a)[:, None] + ACTIONS @ truth.h)
    noisy = execute(x, u, paired)
    y = noisy.y.reshape(-1, 4)
    check(y-y[:, :1], mu-mu[:, :1])
    check(mu[:, 1]-mu[:, 0], mu[:, 3]-mu[:, 2])
    check(mu[:, 2]-mu[:, 0], mu[:, 3]-mu[:, 1])
    # Keep plans and initial states intact, destroy all post-action measurements.
    paired.fill(np.nan)
    noisy.x[:, 1:] = np.nan
    for key, model in models.items():
        check(model.candidates(noisy.x[::4, 0]), locked[key])
    return mu


def choose(pred):
    d = abs(pred[:, None, :] - GOALS[None, :, None])
    return np.argmax(d <= d.min(axis=2, keepdims=True)+TOL, axis=2)


def cost(mu, sigma):
    d = abs(mu[:, None, :]-GOALS[None, :, None])
    if sigma == 0:
        return d
    return sigma*np.sqrt(2/np.pi)*np.exp(-.5*(d/sigma)**2) + d*erf(d/(np.sqrt(2)*sigma))


def rmse(error):
    return np.sqrt(np.mean(error**2))


def score(pred, mu, sigma):
    selected = choose(pred)
    optimal = choose(mu)
    costs = cost(mu, sigma)
    best = costs.min(axis=2)
    check(np.take_along_axis(costs, optimal[..., None], axis=2)[..., 0], best)
    chosen = np.take_along_axis(costs, selected[..., None], axis=2)[..., 0]
    loss = chosen-best
    assert loss.min() >= -TOL
    result = dict(mu_rmse=rmse(pred-mu), L=loss.mean(axis=1).mean(),
                  cost=chosen.mean(axis=1).mean(), best=best.mean(axis=1).mean())
    check(result["cost"]-result["best"], result["L"])
    for i, action in enumerate("ABCD"[:mu.shape[1]]):
        result["chosen_"+action] = (selected == i).mean()
        result["optimal_"+action] = (optimal == i).mean()
    for key, j, i in [("BA", 1, 0), ("DC", 3, 2), ("CA", 2, 0), ("DB", 3, 1)]:
        if j < mu.shape[1]:
            error = (pred[:, j]-pred[:, i]) - (mu[:, j]-mu[:, i])
            result[key+"_bias"] = error.mean()
            result[key+"_rmse"] = rmse(error)
    return result


def save_fit(tables, key, model, truth):
    g, m = key["group"], key["method"]
    limit = truth.coefficients(g, m)
    terms = ["intercept", "phi", "omega"] + ([f"u{j}" for j in range(T)] if m == "segment" else ["u"])
    targets = ["phi_next", "omega_next"] if m == "step" else ["Y"]
    for term, fitted, ref in zip(terms, model.beta, limit):
        for name, value, expected in zip(targets, np.atleast_1d(fitted), np.atleast_1d(ref)):
            tables["coefficients"].append(dict(**key, rank=model.rank, columns=len(terms), target=name,
                                               term=term, fitted=value, population=expected))
    limit_h = {"first": [truth.first[g]], "segment": truth.segment[g], "step": truth.h}[m]
    response = model.response()
    if m != "step":
        check(response, model.beta[3:])
    for j, val in enumerate(response):
        tables["response"].append(dict(**key, t=j, fitted=val, population=limit_h[j], truth=truth.h[j]))


def repeat(r, tables, angles):
    # Materialize all four streams before any group is generated or evaluated.
    inputs = {}
    for stream, split in enumerate(("train", "log")):
        random = rng(r, stream)
        inputs[split] = np.repeat(initial(random, N), K, axis=0), sources(random, N*K)
    random = rng(r, 2)
    x0, noise = initial(random, TEST), process(random, TEST)
    random = rng(r, 3)
    audit = initial(random, 1), sources(random, 1)
    train = collect(r, "train", *inputs["train"], tables)
    logs = collect(r, "log", *inputs["log"], tables)
    for batch in (train, logs):
        for g, log in batch.items():
            angles[g].append(np.stack((log.u, log.x[:, 1:, 0], log.x[:, 1:, 1],
                                       DT*np.cumsum(log.x[:, 1:, 1], axis=1))))
    dist = {row["group"]: row for row in tables["distance"] if row["r"] == r}
    for name in QUANTILES.keys() | set("ABCD"):
        check(dist["P"][name], dist["F"][name])
    models = {(g, m): fit(train[g], m) for g in GROUPS for m in METHODS}
    locked = {key: model.candidates(x0) for key, model in models.items()}
    for prediction in locked.values():
        prediction.setflags(write=False)

    truth = analytic()
    check_truth(truth, *audit)
    mu = intervention(truth, x0, noise, models, locked)
    compact = pd.DataFrame(dict(r=r, origin=np.arange(TEST), sigma=truth.sigma))
    for prefix, values in [("mu", mu), ("P", locked["P", "segment"]), ("F", locked["F", "segment"])]:
        for j, action in enumerate("ABCD"):
            compact[prefix+"_"+action] = values[:, j]
    tables["compact"].append(compact)
    scores, log_errors = {}, {}
    for (g, m), model in models.items():
        key = dict(r=r, group=g, method=m)
        save_fit(tables, key, model, truth)
        actual = logs[g]
        own = rmse(model.predict(actual.x[:, 0], actual.u)-actual.y)
        if g == "F" or (g, m) == ("P", "segment"):
            f = logs["F"]
            log_errors[g, m] = rmse(model.predict(f.x[:, 0], f.u)-f.y)
        pred = locked[g, m]
        for count in (2, 4):
            if count > pred.shape[1]:
                continue
            values = score(pred[:, :count], mu[:, :count], truth.sigma)
            tables["metrics"].append(dict(**key, task="ABCD"[:count], log_rmse=own,
                                          on_F=log_errors.get((g, m), np.nan), **values))
            if count == 4:
                scores[g, m] = values["L"]

    limits = {}
    for g in ("P", "F"):
        pred = truth.limit(g, x0)
        values = score(pred, mu, truth.sigma)
        limits[g] = values["L"]
        tables["limits"].append(dict(r=r, group=g, **values))
    check(limits["P"], 0.)
    p, f, step = ("P", "segment"), ("F", "segment"), ("F", "step")
    result = dict(r=r, P=scores[p], F=scores[f], delta=scores[f]-scores[p],
                  population_P=limits["P"], population_F=limits["F"],
                  population_delta=limits["F"]-limits["P"])
    for other, tag in [(p, "P_segment"), (step, "F_step")]:
        log_diff = log_errors[f] - log_errors[other]
        loss_diff = scores[f] - scores[other]
        result[tag+"_log_diff"] = log_diff
        result[tag+"_loss_diff"] = loss_diff
        result[tag+"_reversal"] = (log_diff < -TOL and loss_diff > TOL)
    tables["paired"].append(result)
    return truth


def reference(truth):
    config = dict(dt_s=DT, steps=T, V=V, c=C, initial_phi=[-6, 6], initial_omega="c*phi + 3*z0",
                  phi_next=[.60, .40, 1.5], omega_next=[.55, .45*C, 2.], psi0=0.,
                  intent="8 + 5*zm", feedback="m + 3*zu - .8*(phi-phi_nom) - .35*(omega-omega_nom)",
                  donor_P="(i+1)%16", donor_I="(i+1+t)%16", starts=N, copies=K, evaluation=TEST,
                  plans=dict(zip("ABCD", ACTIONS.tolist())), goals=GOALS.tolist(), tolerance=TOL,
                  rng="NumPy PCG64", numpy=np.__version__, seed_sequence=[SEED, "r", "stream"],
                  r=list(range(REPS)), streams=["train", "log", "intervention", "truth_check"],
                  draw_order=["phi0 uniform", "z0", "zm", "zu", "zphi", "zomega"],
                  layout="Row-major separate arrays. Intervention omits zm and zu. Truth check has one start.",
                  ols="float64 lstsq rcond=None with intercept")
    (OUT / "config.json").write_text(json.dumps(config, indent=2)+"\n")
    ref = dict(a=truth.a.tolist(), h=truth.h.tolist(), sigma=truth.sigma, n=truth.n.tolist(),
               B=truth.B.tolist(), first=truth.first, F_segment=truth.segment["F"].tolist(),
               BA_DC=8*truth.h[0], CA_DB=8*truth.h[1:3].sum())
    (OUT / "truth.json").write_text(json.dumps(ref, indent=2)+"\n")


def summarize(tables, angles):
    frames = {k: pd.concat(v, ignore_index=True) if k == "compact" else pd.DataFrame(v)
              for k, v in tables.items()}
    assert len(frames["compact"]) == TEST*REPS
    assert frames["coefficients"].groupby(["r", "group", "method"]).ngroups == 180
    metrics = frames["metrics"]
    assert len(metrics) == 15*REPS
    frames["means"] = metrics.drop(columns="r").groupby(["task", "group", "method"]).mean().reset_index()
    frames["response_summary"] = frames["response"].groupby(["group", "method", "t"]).agg(
        fitted=("fitted", "mean"), sd=("fitted", "std"), population=("population", "first"),
        truth=("truth", "first")).reset_index()
    rows = []
    for g, samples in angles.items():
        u, phi, omega, psi = np.concatenate(samples, axis=1)
        for name, values in [("u", u), ("phi", phi), ("omega", omega), ("psi", psi), ("Y", psi[:, -1])]:
            rows.append(dict(group=g, variable=name, n=values.size, **quantiles(values)))
    frames["angles"] = pd.DataFrame(rows)
    paired = frames["paired"]
    delta = paired.delta
    largest = delta.idxmax()
    trim = delta.drop(largest).mean()
    summary = dict(mean=delta.mean(), sample_sd=delta.std(ddof=1), positive=int((delta > TOL).sum()),
                   tied=int((abs(delta) <= TOL).sum()), negative=int((delta < -TOL).sum()),
                   removed_r=int(paired.loc[largest, "r"]), without_max=trim)
    summary["stable_increase"] = bool(summary["mean"] > TOL and summary["positive"] >= 16 and trim > TOL)
    for name in paired.columns.drop(["r", "delta"]):
        summary[name] = int(paired[name].sum()) if name.endswith("reversal") else paired[name].mean()
    for name, frame in frames.items():
        frame.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))
    return frames


def plot(frames):
    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    fig = Figure(figsize=(14, 8.1), layout="constrained")
    axes = fig.subplots(2, 3)
    blue, green, orange, purple = "#22679d", "#008474", "#ca592c", "#864a91"
    response = frames["response_summary"]
    for ax, g, title in zip(axes[0], GROUPS, ["逐格独立开环", "持续开环", "闭环反馈"]):
        sub = response[response.group == g].set_index("method")
        seg, step = sub.loc["segment"], sub.loc["step"]
        ax.plot(seg.t, seg.truth, color="#202832", lw=2., label="干预真值")
        ax.plot(seg.t, seg.population, color=orange, ls=":", lw=2.3, label="D段总体")
        ax.plot(seg.t, seg.fitted, color=blue, lw=1.3, marker="o", ms=4, label="D段")
        ax.plot(step.t, step.fitted, color=green, ls="--", marker="x", ms=5, label="M步")
        ax.scatter(0, sub.loc["first", "fitted"], color=purple, marker="D", s=36, label="D首", zorder=4)
        ax.axhline(0, lw=.8, color="#586572")
        ax.set_title(g+"   "+title, fontproperties=font, fontsize=13, loc="left")
        ax.set_xticks(range(T))
        ax.set_xlabel("增加 1° 参考的格号", fontproperties=font)
        ax.set_ylabel("两秒航向响应 (°)", fontproperties=font)
        ax.legend(prop=font, ncol=2, frameon=False, loc="lower left" if g == "I" else "upper right")
    # Keep the two persistent groups on an identical scale.
    low, high = zip(*(ax.get_ylim() for ax in axes[0, 1:]))
    for ax in axes[0, 1:]:
        ax.set_ylim(min(low), max(high))

    means = frames["means"].query("task == 'ABCD'").set_index(["group", "method"])
    labels = ["P · D段", "F · D段", "F · M步"]
    order = [("P", "segment"), ("F", "segment"), ("F", "step")]
    for ax, field, title, ylabel in zip(axes[1], ["on_F", "L"],
                                        ["同一份 F 日志 · 离线重放", "同一四选一任务 · 期望选错损失"],
                                        ["航向 RMSE (°)", "平均 L (°)"]):
        bars = ax.bar(range(3), means.loc[order, field], color=[blue, orange, green], width=.59)
        ax.bar_label(bars, fmt="%.4f", padding=3)
        ax.set_title(title, fontproperties=font, fontsize=13, loc="left")
        ax.set_ylabel(ylabel, fontproperties=font)
        ax.set_xticks(range(3), labels, fontproperties=font)
        ax.margins(y=.17)
    ax = axes[1, 2]
    paired = frames["paired"]
    ax.bar(paired.r, paired.delta, color=np.where(paired.delta >= 0, orange, blue))
    ax.axhline(0, color="#202832", lw=.9)
    ax.axhline(paired.delta.mean(), color="#202832", ls="--", label="20 次均值")
    ax.set_title("主比较 · D段的 F 减 P", fontproperties=font, fontsize=13, loc="left")
    ax.set_ylabel("配对损失差 (°)", fontproperties=font)
    ax.set_xlabel("独立重复编号", fontproperties=font)
    ax.set_xticks(range(REPS))
    ax.tick_params(axis="x", labelsize=8)
    for item in paired[paired.delta < -TOL].itertuples():
        ax.annotate(f"{item.delta:+.5f}", (item.r, item.delta), xytext=(0, -11),
                    textcoords="offset points", ha="center", fontsize=9, color=blue)
    ax.margins(y=.12)
    ax.legend(prop=font, frameon=False)
    for ax in axes.ravel():
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "control.png", dpi=150)


def main():
    OUT.mkdir(exist_ok=True)
    tables = {k: [] for k in ("excitation", "distance", "coefficients", "response", "compact",
                              "metrics", "limits", "paired")}
    angles = {g: [] for g in GROUPS}
    for r in range(REPS):
        truth = repeat(r, tables, angles)
        print(f"r={r:02d} complete, nine full-rank fits", flush=True)
    reference(truth)
    plot(summarize(tables, angles))


if __name__ == "__main__":
    main()
