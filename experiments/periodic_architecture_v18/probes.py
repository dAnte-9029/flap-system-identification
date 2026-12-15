from features import *

NAMES = ["vN", "vE", "vDc", "vDs", "qc", "qs"] + [
    f"{a}_{lag}" for lag in [40, 100, 200, 400] for a in AXES
]


def standard(x, tr):
    return (x - x[tr].mean(0)) / x[tr].std(0).clip(1e-7)


def ridge(x, y, tr, fit, test):
    a = standard(x, fit)
    mu = y[fit].mean(0)
    g = a[fit].T @ a[fit]
    b = a[fit].T @ (y[fit] - mu)
    grid = np.array([0.01, 1, 100, 1000])
    coef = np.stack([np.linalg.solve(g + l * np.eye(len(g)), b) for l in grid])
    errs = ((a[test] @ coef + mu - y[test]) ** 2).mean(1)
    reg = grid[errs.argmin(0)]
    a = standard(x, tr)
    mu = y[tr].mean(0)
    g = a[tr].T @ a[tr]
    b = a[tr].T @ (y[tr] - mu)
    w = np.empty_like(b)
    for l in np.unique(reg):
        w[:, reg == l] = np.linalg.solve(g + l * np.eye(len(g)), b[:, reg == l])
    return a @ w + mu, reg


def nonlinear(x, y, tr, seed):
    torch.manual_seed(seed)
    a = torch.tensor(standard(x, tr), dtype=torch.float32)
    z = torch.tensor(standard(y, tr), dtype=torch.float32)
    net = nn.Sequential(nn.Linear(a.size(1), 64), nn.SiLU(), nn.Linear(64, y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(30):
        for ix in torch.tensor(tr)[torch.randperm(len(tr))].split(256):
            opt.zero_grad()
            (net(a[ix]) - z[ix]).square().mean().backward()
            opt.step()
    return net(a).detach().numpy() * y[tr].std(0) + y[tr].mean(0), np.zeros(y.shape[1])


def main(nl):
    torch.set_num_threads(1)
    wins = [windows(p) for p in PARTS]
    tf, vf = [a.flight.to_numpy() for a in wins]
    assert not set(tf) & set(vf)
    valid = np.arange(len(vf)) + len(tf)
    yall = np.concatenate([np.load(WORK / (p + ".npy")) for p in PARTS])
    group = []
    for cols in [slice(0, 6)] if nl else [slice(0, 6), slice(6, None)]:
        y = yall[:, cols]
        keep = np.isfinite(y[:, 0])
        tr = np.flatnonzero(keep[: len(tf)])
        test = np.isin(tf, np.unique(tf)[::5])[tr]
        dev = valid[keep[valid]]
        f = vf[keep[valid]]
        w = pd.get_dummies(f, dtype=float).values.T
        w /= w.sum(1, keepdims=True)
        group.append((cols, y, tr, tr[~test], tr[test], dev, w))
    rows = []

    def probe(m, s, k, kind, p, x):
        for cols, y, tr, fit, test, dev, w in group:
            pred, reg = nonlinear(x, y, tr, s) if nl else ridge(x, y, tr, fit, test)
            mse = w @ ((pred[dev] - y[dev]) ** 2)
            for a, r, e in zip(NAMES[cols], reg, mse.T):
                rows.append([m, s, k, kind, p, a, r, *e])

    if not nl:
        raw = np.concatenate([arrays(p)[0] for p in PARTS])
        probe("raw", 0, 0, "history", "ref", raw.reshape(len(raw), -1).astype(float))
    for m in ["gru", "lstm", "gruRC", "lstmRC"] if nl else MODELS + ["gruRC", "lstmRC"]:
        for s in SEEDS:
            data = dict(np.load(WORK / f"{m}{s}_fp32.npz"))
            for i, k in enumerate(STEPS):
                if nl and k not in (0, 99):
                    continue
                x = data["input"][:, i].astype(float)
                probe(m, s, k, "input", "P0", x)
                for kind, z in data.items():
                    if kind == "input" or (nl and kind != "head"):
                        continue
                    a = z[:, i].astype(float)
                    probe(m, s, k, kind, "P1", a)
                    probe(m, s, k, kind, "P2", np.c_[x, a])
            print(m, s, flush=True)
    pd.DataFrame(
        rows,
        columns=[
            "model",
            "seed",
            "step",
            "feature",
            "probe",
            "target",
            "alpha",
            *sorted(set(vf)),
        ],
    ).to_parquet(WORK / ("nl.parquet" if nl else "ridge.parquet"))


if __name__ == "__main__":
    main("nl" in sys.argv)
