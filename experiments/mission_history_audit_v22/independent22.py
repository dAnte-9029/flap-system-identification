from audit22 import *


@torch.no_grad()
def verify(d, s, n):
    ck = checkpoint(path(n, s))
    r = restore(n, s)
    idx = np.linspace(0, len(d.r) - 1, 96, dtype=int)
    x = raw(d, idx, "cpu")
    h, t, o = encode(r, x)
    stat = ck["stats"]
    mu = np.array(stat["ym"])
    scale = np.array(stat["ys"])
    history = (d.y[idx, :26].astype(float) - mu) / scale
    z = history[:, -16:, [0, 1, 4, 5, 6, 7]][:, ::-1]
    z -= z.mean(1, keepdims=True)
    origin = d.phase[idx].astype(float)
    order = np.arange(1, 5)
    ang = 2j * np.pi * 0.02 * origin[:, 1, None, None] * order[None, :, None] * np.arange(16)
    cf = np.exp(ang) @ z / 16
    clock = ck["clock"]
    hz = origin[:, 1]
    theta = np.zeros(len(idx))
    rotations = []
    for j in range(24):
        target = clock["bias"] + clock["gain"] * d.u[idx, 26 + j - clock["delay"], 2].astype(float)
        nxt = clock["p"] * hz + (1 - clock["p"]) * target
        theta = theta + np.pi * 0.02 * (hz + nxt)
        hz = nxt
        rotations.append(cf * np.exp(1j * theta[:, None, None] * order[None, :, None]))
    rot = np.stack(rotations, 1)
    features = np.concatenate([rot.real, rot.imag], 2).reshape(len(idx), 24, 48)
    proj = []
    hook = r.net.base.base.output.register_forward_hook(
        lambda mod, args, out: proj.append(out.numpy())
    )
    b = r.net.base(h, t).numpy()
    hook.remove()
    local = np.concatenate([b[:, :24], proj[0][:, :24], t[:, :24].numpy()], 2)

    def linear(z, k):
        return z @ ck["network"][k + ".weight"].numpy().T + ck["network"][k + ".bias"].numpy()

    pq = linear(np.tanh(linear(np.concatenate([features, local], 2), "read.0")), "read.2")
    gate = np.clip((25 - np.arange(1, 25)) / 15, 0, 1)
    gate = gate**2 * (3 - 2 * gate)
    actual = r.net.periodic(h, t, o)
    branch = r.net.read(torch.cat([actual, torch.tensor(local)], 2))
    checks = [
        abs(actual.numpy() - features).max(),
        abs(branch.numpy() - pq).max(),
        abs(gate - r.net.gate.numpy().ravel()).max(),
    ]
    if n == "WH":
        y = b.astype(float)
        y[:, :24, 5:7] += pq * gate[None, :, None]
    else:
        y = r.net(h, t, o).numpy().astype(float)
    checks.append(abs(y * scale + mu - np.load(pred(n, s))[idx]).max())
    return checks


d = Data("dev")
prior = pd.read_csv("seeds.csv").set_index(["seed", "model", "band"])
cols = m.AXES + ["speed", "rate", "p2", "q2"]
rows = []
for s in SEEDS:
    for n in names:
        ck = checkpoint(path(n, s))
        assert (ck["step"], ck["seed"], ck["fold"]) == (8000, s, None)
        assert ck["sample_sha"] == pd.read_csv("initial.csv").set_index("seed").loc[s, "sample"]
        e = (np.load(pred(n, s)).astype(float) - d.y[:, 26:]) ** 2
        rmse = mse = 0.0
        for band, (a, b) in {**m.bands, **m.leads}.items():
            byday = {}
            for (day, flight), ids in d.groups.items():
                v = e[ids, a:b].mean((0, 1))
                byday.setdefault(day, []).append(
                    np.r_[np.sqrt(np.r_[v, v[2:5].sum(), v[5:].sum()]), v[5:7]]
                )
            val = np.mean([np.mean(g, 0) for g in byday.values()], 0)
            err = abs(val - prior.loc[(s, n, band), cols].values)
            rmse = max(rmse, err[:10].max())
            mse = max(mse, err[10:].max())
        rows.append([s, n, rmse, mse, *(verify(d, s, n) if n in ("WH", "F") else [np.nan] * 4)])
out = pd.DataFrame(rows, columns="seed model rmse mse features read gate physical".split())
print(out.max())
assert (out.max().iloc[2:].astype(float) < [2e-6, 1e-9, 1e-5, 3e-5, 5e-8, 6e-5]).all()
out.to_csv("independent.csv", index=False)

# Second route for beat integration: explicitly insert both endpoints and fit by least squares.
from beats import observations, decompose

phi = observations(d)
ix = np.linspace(0, len(phi) - 1, 96, dtype=int)
phi = phi[ix]
e = np.concatenate(
    [
        np.load(pred(n, s))[ix, :, 5:7].astype(float) - d.y[ix, 26:, 5:7]
        for n in names
        for s in SEEDS
    ],
    axis=2,
)
e = np.pad(e, ((0, 0), (1, 0), (0, 0)))
maximum = 0.0
for k in (1, 2):
    expected, _ = decompose(phi, e, k)
    for j, (x, y) in enumerate(zip(phi, e)):
        lo, hi = (k - 1) * 2 * np.pi, k * 2 * np.pi
        a, b = np.interp([lo, hi], x, np.arange(51))
        times = np.r_[a, np.flatnonzero((x > lo) & (x < hi)), b]
        angles = np.interp(times, np.arange(51), x)
        target = np.column_stack([np.interp(times, np.arange(51), col) for col in y.T])
        weights = np.diff(np.r_[a, (times[:-1] + times[1:]) / 2, b])[:, None] / (b - a)
        X = np.column_stack(
            [
                np.ones_like(times),
                np.cos(angles),
                np.sin(angles),
                np.cos(2 * angles),
                np.sin(2 * angles),
            ]
        )
        est = X @ np.linalg.lstsq(X * np.sqrt(weights), target * np.sqrt(weights), rcond=None)[0]
        avg = (weights * target).sum(0)
        check = np.stack(
            [avg**2, (weights * (est - avg) ** 2).sum(0), (weights * (target - est) ** 2).sum(0)],
            1,
        )
        maximum = max(maximum, abs(check - expected[j, :, 1:4]).max())
print("beat independent", maximum)
assert maximum < 1e-12
