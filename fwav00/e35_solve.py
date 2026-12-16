"""Daily transport. All scores are probabilities, and KL uses natural logs."""
from itertools import product
import numpy as np
from scipy.optimize import brentq, linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import xlogy


def kl(w):
    return xlogy(w, w * w.size).sum()


def cert(s, w, k, upper, eta):
    n, m = w.shape
    val = (w * s).sum()
    err = max(abs(w.sum(1) - 1 / n).max(), abs(w.sum(0) - 1 / m).max())
    cost = kl(w)
    assert err <= 1e-10 and w.min() >= -1e-12 and cost - k <= 1e-9
    assert -1e-10 <= upper - val <= 1e-7, (val, upper, k, cost)
    return dict(
        value=val,
        upper=max(upper, val),
        gap=max(0.0, upper - val),
        eta=eta,
        KL=cost,
        excess=max(cost - k, 0.0),
        marginal=err,
        negative=max(-w.min(), 0.0),
    )


def linear(s):
    n, m = s.shape
    mat = np.vstack([np.repeat(np.eye(n), m, axis=1), np.tile(np.eye(m), n)])
    b = np.r_[np.full(n, 1 / n), np.full(m, 1 / m)]
    res = linprog(
        -s.ravel(),
        A_eq=csr_matrix(mat),
        b_eq=b,
        method="highs",
        options=dict(
            threads=1,
            parallel=False,
            dual_feasibility_tolerance=1e-10,
            primal_feasibility_tolerance=1e-10,
        ),
    )
    assert res.success, res.message
    dual = -res.eqlin.marginals
    slack = (dual @ mat).reshape(n, m) - s
    ub = b @ dual + max(0.0, -slack.min())
    w = res.x.reshape(n, m)
    return w, cert(s, w, np.inf, ub, 0.0), slack, dual


def scale(kernel):
    n, m = kernel.shape
    v = np.ones(m)
    for it in range(20000):
        u = (1 / n) / (kernel @ v)
        v = (1 / m) / (kernel.T @ u)
        if it % 4 == 3 and abs(u * (kernel @ v) - 1 / n).max() < 2e-14:
            return u[:, None] * kernel * v, u, v
    raise ArithmeticError("scaling stalled")


def face(w, slack):
    # A tight edge can carry positive mass iff it closes a residual cycle.
    n, m = w.shape
    tight = (slack <= 1e-11) | (w > 0)
    adj = np.zeros((n + m, n + m), bool)
    adj[:n, n:] = tight
    adj[n:, :n] = w.T > 0
    _, parts = connected_components(csr_matrix(adj), connection="strong")
    mask = tight & (parts[:n, None] == parts[n:])
    return scale(mask.astype(float))[0]


def potentials(s, w, k, eta):
    # Recover row/column potentials from positive optimal weights.
    residual = s - eta * np.log(w * w.size)
    a = residual[:, 0]
    b = residual[0] - a[0]
    return (
        eta * k
        + a.mean()
        + b.mean()
        + eta * np.expm1((s - a[:, None] - b) / eta).mean()
    )


def optimize(s, k, lp=None):
    n, m = s.shape
    uniform = np.full_like(s, 1 / s.size, dtype=float)
    interaction = s - s[:, 0, None] - s[0] + s[0, 0]
    if abs(interaction).max() < 1e-14 or k == 0:
        return uniform, cert(
            s, uniform, k, s.mean() + (0 if k == 0 else abs(interaction).max() * 2), 0.0
        )
    if lp is not None:
        w = face(lp[0], lp[2])
        if kl(w) <= k + 1e-13:
            return w, cert(s, w, k, lp[1]["upper"], 0.0)
    span = np.ptp(s)

    def mass(beta):
        return scale(np.exp((s - s.max()) * beta))[0]

    def diff(beta):
        return kl(mass(beta)) - k

    hi = 1 / span
    while True:
        if hi * span > 64 and lp is None:
            lp = linear(s)
            w = face(lp[0], lp[2])
            if kl(w) <= k + 1e-13:
                return w, cert(s, w, k, lp[1]["upper"], 0.0)
        if diff(hi) >= 0:
            break
        hi *= 2
    beta = brentq(diff, 0, hi, xtol=1e-13, rtol=1e-14)
    w = mass(beta)
    ub = potentials(s, w, k, 1 / beta)
    return w, cert(s, w, k, ub, 1 / beta)


def toy():
    # Two complementary targets per row. Independent scalar solution by
    # symmetry: within each sign class, all rows have identical masses.
    k = 0.08

    def scalar(z):
        a = int(z.sum())
        if a in (0, 3):
            return 0.5

        def value(t):
            q = (1.5 - a * t) / (3 - a)
            return (a * t + (3 - a) * (1 - q)) / 3

        def ent(t):
            q = (1.5 - a * t) / (3 - a)

            def f(p):
                return p * np.log(2 * p) + (1 - p) * np.log(2 - 2 * p)

            return (a * f(t) + (3 - a) * f(q)) / 3

        return value(brentq(lambda t: ent(t) - k, 0.5, min(1, 1.5 / a) - 1e-10))

    states = np.array(list(product([0.0, 1.0], repeat=3)))
    worlds = np.stack([states, 1 - states], axis=2)
    bias = np.array([0.7, 0.3, 0.3])
    prob = np.prod(np.where(states, bias, 1 - bias), axis=1)
    expected = np.einsum("i,ijk->jk", prob, worlds)
    wp = optimize(expected, k)[0]
    wn = optimize(worlds[1], k)[0]
    a = (wn * expected).sum()
    b = (wp * expected).sum()
    values = np.array([optimize(h, k)[1]["value"] for h in worlds])
    gaps = values - (wp * worlds).sum((1, 2))
    c = prob @ values
    # N=P and a point mass on the second world, respectively.
    identical_M = b - (optimize(expected, k)[0] * expected).sum()
    deterministic_I = values[1] - (wn * worlds[1]).sum()
    checks = np.r_[
        values - [scalar(z) for z in states],
        b - (0.3 + 0.4 * scalar(states[4])),
        c - b - prob @ gaps,
        (b - a) + prob @ gaps - (c - a),
        identical_M,
        deterministic_I,
    ]
    assert gaps.min() >= -1e-12 and abs(checks).max() < 1e-9 and b >= a and c > b
    # A slack budget must return the maximum-entropy optimal face.
    flat = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    w, r = optimize(flat, np.log(3), linear(flat))
    np.testing.assert_allclose(w, flat / flat.sum(1)[:, None] / 3, atol=1e-12)
    assert r["KL"] < np.log(3)
    return dict(
        worlds=8,
        identical_M=identical_M,
        deterministic_I=deterministic_I,
        A=a,
        B=b,
        C=c,
        max_error=abs(checks).max(),
        min_gap=gaps.min(),
    )


if __name__ == "__main__":
    print(toy())
