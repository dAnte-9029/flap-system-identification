from score import *


def synthetic():
    rng = np.random.default_rng(20261222)
    n = 6000
    t = np.arange(-25, 51)
    p = (rng.uniform(0, tau, (n, 1)) + tau * 0.08 * t) % tau
    base = np.array([0.4, -0.3, 0.1, 0.2])
    for persist in [False, True]:
        dev = rng.normal(0, 0.2, (n, 4)) * persist
        y = (B(p) @ (base + dev)[..., None]) + rng.normal(0, 0.1, (*p.shape, 1))
        b, a, ok, *_ = fit(np.repeat(y, 8, axis=2), p, 24)
        local = a[:, :, 0]

        def mse(c):
            e = y[:, 26:39, 0] - b[:, :1] - (B(p[:, 26:39]) @ c[..., None])[..., 0]
            return np.mean(e**2, axis=1)

        S = mse(local)
        G = mse(base) - S
        M = mse(np.roll(local, 1, axis=0)) - S
        assert ok.all()
        print("synthetic", persist, G.mean(), M.mean(), M.std() / np.sqrt(n))
        if persist:
            assert min(G.mean(), M.mean()) > 0.05
        else:
            assert G.mean() < 0 and abs(M.mean()) < 3 * M.std() / np.sqrt(n)
    absolute = np.unwrap(p)
    np.testing.assert_allclose(np.diff(absolute), tau * 0.08, atol=1e-12)
    rot = []
    for h, (a, b) in enumerate(base.reshape(2, 2), 1):
        c = np.cos(h * p[:, 25])
        s = np.sin(h * p[:, 25])
        rot.extend([a * c + b * s, b * c - a * s])
    diff = abs(
        B(p) @ base - (B(absolute - absolute[:, 25:26]) @ np.array(rot).T[..., None])[..., 0]
    ).max()
    print("basis", diff)
    assert diff < 1e-12


def causality():
    raw, y, u, ph, age = data()
    z = dict(np.load("local/locked.npz"))
    s = z["sel"]
    d = raw[s].reset_index(drop=True)
    assert d.sort_values("t_us").groupby("flight").t_us.diff().min() > 1500000
    for name in "XL":
        a = d[z[name + "ok"]]
        b = d.iloc[z[name][a.index]]
        assert (a.date.values == b.date.values).all()
        if name == "X":
            assert (a.sha256.values != b.sha256.values).all()
        else:
            assert (a.sha256.values == b.sha256.values).all() and min(
                a.t_us.values - b.t_us.values
            ) >= 5000000
    assert all(len(set(d.flight.values[j])) == 12 for j in z["nn"])
    o = ph[s, 25]
    th = predict(o, u[s], d.fold.values)
    pred = forecasts(z["a"], z, th)
    y[:, 26:] += 100
    ph[:, 26:] *= -3
    sel, x, a, *_ = history(raw, y, u, ph, age)
    assert np.array_equal(sel, s)
    nn, pairs = build(d, x[s], False)
    for k, v in dict(nn=nn, x=x[s], a=a[s], **pairs).items():
        np.testing.assert_array_equal(v, z[k])
    np.testing.assert_array_equal(pred, forecasts(a[s], z, predict(ph[s, 25], u[s], d.fold.values)))
    i = np.arange(0, len(d), 17)
    for k in range(1, 51):
        w = u[s][i]
        w[:, 26 + k :] += 100
        np.testing.assert_array_equal(predict(o[i], w, d.fold.values[i])[:, :k], th[i, :k])
    print("identity, timing, neighbor uniqueness, future perturbation and 50 suffix checks passed")


if __name__ == "__main__":
    synthetic()
    causality()
