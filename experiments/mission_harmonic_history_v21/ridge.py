from mission21 import *


def features(d, mode, k, f0):
    h = d.y[:, 10:26].astype(float)
    u = d.u[:, 10:26].astype(float)
    phi, f = d.phase.astype(float).T
    a = np.stack([np.cos(phi), np.sin(phi), np.cos(2 * phi), np.sin(2 * phi)], 1)
    m = h.mean(1)
    hist = np.concatenate([h, u], 2).reshape(len(h), -1)
    inter = np.column_stack([m, h[:, -1] - m, d.u[:, 26], f])
    x = [hist, a, f[:, None], (inter[:, :, None] * a[:, None]).reshape(len(h), -1)]
    if mode == 6:
        x.append(hist * (f - f0)[:, None])
    if mode in (2, 3, 4, 5):
        nu = 0.04 * np.pi * (np.full_like(f, f0) if mode == 2 else f)
        theta = (
            nu[:, None, None]
            * np.arange(1, 5)[None, :, None]
            * (np.arange(16) + {4: k, 5: -k}.get(mode, 0))
        )
        y = (h[:, ::-1] - m[:, None])[:, :, [0, 1, 4, 5, 6, 7]]
        x.append((np.concatenate([np.cos(theta), np.sin(theta)], 1) @ y / 16).reshape(len(h), -1))
    return np.column_stack(x)


def main():
    t, d = Data("train"), Data("dev")
    f0 = t.phase[:, 1].mean(dtype=float)
    jobs = [(n, s) for n in ("B0", "B1") for s in SEEDS]
    y = np.stack([t.y[:, 26:36, 5:7] - t.pred(n, s)[:, :10, 5:7] for n, s in jobs], 2).astype(float)
    rows = []
    stats = []
    for mode in range(7):
        c = np.zeros((len(d.r), 14, len(jobs), 2))
        for k in range(10):
            if mode == 0:
                break
            if k == 0 or mode in (4, 5):
                x, z = [features(b, mode, k + 1, f0) for b in (t, d)]
                mu = x.mean(0)
                sd = x.std(0).clip(1e-9)
                x = (x - mu) / sd
                z = (z - mu) / sd
                gram = x.T @ x + np.eye(x.shape[1]) * 0.01 * len(x)
            target = y[:, k].reshape(len(x), -1)
            off = target.mean(0)
            coef = np.linalg.solve(gram, x.T @ (target - off))
            c[:, k] = (z @ coef + off).reshape(len(z), -1, 2)
            np.savez(L / f"R{mode}_{k}.npz", coef=coef, off=off, mu=mu, sd=sd, f0=f0)
        c[:, 10:] = c[:, 9:10] * np.array([0.896, 0.648, 0.352, 0.104])[None, :, None, None]
        for j, (n, s) in enumerate(jobs):
            p = d.pred(n, s)
            r = d.y[:, 26:40, 5:7] - p[:, :14, 5:7]
            p[:, :14, 5:7] += c[:, :, j]
            rows.append(d.score(p, n + "R" + str(mode), s, bands))
            for (day, flight), ii in d.groups.items():
                for band, (lo, hi) in dict(list(bands.items())[:3], tail=(10, 14)).items():
                    for i, ax in enumerate("pq"):
                        a = r[ii, lo:hi, i]
                        b = c[ii, lo:hi, j, i]
                        cross = (a * b).mean()
                        power = (b * b).mean()
                        stats.append(
                            [
                                n,
                                s,
                                mode,
                                day,
                                flight,
                                band,
                                ax,
                                np.sqrt(((a - b) ** 2).mean()),
                                power,
                                2 * cross,
                                cross / np.sqrt((a * a).mean() * power) if power else np.nan,
                            ]
                        )
        print(mode, flush=True)
    df = pd.concat(rows)
    df.to_csv("ridge_flights.csv.gz", index=False)
    pd.DataFrame(
        stats, columns="base seed mode date flight band axis rmse energy twice_cross cosine".split()
    ).to_csv("ridge_terms.csv.gz", index=False)
    print(reduce(df)[2].xs("120-200", level="band")[["p", "q", "rate"]])


if __name__ == "__main__":
    main()
