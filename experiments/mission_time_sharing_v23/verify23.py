from model23 import *

d = Data("dev")
a = pd.read_csv("effects_members.csv").set_index(["model", "seed", "band"])
cols = m.AXES + ["speed", "rate", "p2", "q2"]
rows = []
for n in models:
    for s in SEEDS:
        y = np.load(pred(n, s)).astype(float)
        err = (y - d.y[:, 26:]) ** 2
        mx = np.zeros(len(cols))
        for band, (i, j) in {**m.bands, **m.leads}.items():
            vals = {}
            for (dt, f), ix in d.groups.items():
                v = err[ix, i:j].mean((0, 1))
                vals.setdefault(dt, []).append(
                    np.r_[np.sqrt(np.r_[v, v[2:5].sum(), v[5:].sum()]), v[5:7]]
                )
            rec = np.mean([np.mean(z, axis=0) for z in vals.values()], axis=0)
            mx = np.maximum(mx, np.abs(rec - a.loc[(n, s, band), cols].to_numpy()))
        assert mx[:10].max() < 2e-6 and mx[10:].max() < 1e-9
        rows.append([n, s, *mx])
pd.DataFrame(rows, columns=["model", "seed", *cols]).to_csv("independent.csv", index=False)
# Second route for beat integration: explicitly insert both endpoints and fit by least squares.
from beats import observations, decompose

phi = observations(d)
ix = np.linspace(0, len(phi) - 1, 96, dtype=int)
phi = phi[ix]
e = np.concatenate(
    [
        np.load(pred(n, s))[ix, :, 5:7].astype(float) - d.y[ix, 26:, 5:7]
        for n in models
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
