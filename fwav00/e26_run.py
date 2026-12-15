"""Score one visible path per start. Separately value knowing the response."""
import json
import numpy as np
import pandas as pd
from e26_prepare import (
    LOCAL,
    OUT,
    frozen,
    MODELS,
    SEEDS,
    DAYS,
    READINGS,
    SCALES,
    assign,
    ids,
    cached,
    avg,
    templates,
    residual,
)

SOURCES = ["NN", "PP", "NP", "PN"]
EPS = 1e-9


def score(a, obs, c, d0, w):
    r = 2 * a[:, :, None] * (obs - c) - d0
    return np.einsum("aij,kij->ka", r, w)


def discriminate(x, t, paths):
    main = x.loc[ids(pd.read_pickle(LOCAL / "blocks.pkl"))]
    f = cached(main, t, paths, "F")
    arms = assign(12)
    rows = []
    for s in SEEDS:
        with np.load(LOCAL / f"fixed{s}.npz") as fixed:
            np.testing.assert_array_equal(main.index, fixed["ids"])
            c, n, p, ps, w = [fixed[k] for k in ["c", "n", "p", "ps", "w"]]
        e = residual(f, main, t, s)
        source = {"N": n, "P": ps}
        for scale in SCALES:
            for pair in SOURCES:
                d = np.column_stack([source[pair[0]][:, :10], source[pair[1]][:, 10:]])
                obs = c + scale * e + arms[:, :, None] * d / 2
                values = score(arms, obs, c, (n + p) / 2, w)
                assert np.isfinite(values).all()
                np.savez(
                    LOCAL / f"trial{s}_{scale}_{pair}.npz",
                    a=arms,
                    obs=obs,
                    scores=values,
                )
                for key, v in zip(READINGS, values):
                    signed = v if pair[0] == "N" else -v
                    ties = int(sum(abs(v) <= EPS))
                    wins = int(sum(signed > EPS))
                    rows.append(
                        dict(
                            readout=key,
                            scale=scale,
                            held=s,
                            source=pair,
                            assignments=len(v),
                            wins=wins,
                            ties=ties,
                            rate=(wins + ties / 2) / len(v),
                        )
                    )
    result = pd.DataFrame(rows)
    assert len(result) == 96
    result.to_csv(OUT / "scenarios.csv", index=False)
    summaries = []
    for (key, l), g in result.groupby(["readout", "scale"]):
        same = g.source.isin(["NN", "PP"])
        assert same.sum() == 6 and len(g) == 12
        weakest = g[g.rate == g.rate.min()]
        summaries.append(
            dict(
                readout=key,
                scale=l,
                same=g[same].rate.min(),
                cross=g[~same].rate.min(),
                W=g.rate.min(),
                weakest=" ".join(f"{r.source}-{r.held}" for r in weakest.itertuples()),
            )
        )
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "worst.csv", index=False)
    return summary.pivot(index="readout", columns="scale", values="W")


def regret(y, r):
    # model x action x start x target
    loss = abs(y[..., None] - np.arange(121) * 0.25) + 0.25 * abs(r[..., None])
    return (loss - loss.min(axis=1, keepdims=True)).max(0).min(0)


def value(x, t, paths):
    sub = x[x.S & (x["mode"] == 3)]
    a, b = [cached(sub, t, paths, k) for k in "AB"]
    y = np.stack([z[:, :, :10].sum(-1) for z in (a, b)], axis=1)
    start = np.degrees(t[sub.idx, 5, 0]) * sub.sign.to_numpy()
    r = np.stack([z[:, :, 10:].sum(-1) + start for z in (a, b)], axis=1)
    rs = {"raw": [], "yaw_only": []}
    for j, s in enumerate(SEEDS, 1):
        rs["raw"].append(regret(y[[0, j]], r[[0, j]]))
        c = templates(a, b, s)[0][:, :10].sum(1)
        d = y[[0, j], 1] - y[[0, j], 0]
        centered = c + d[:, None, :] * np.array([-0.5, 0.5])[None, :, None]
        common = (r[0] + avg(r, s)) / 2
        v = regret(centered, common[None])
        assert (v <= abs(d[0] - d[1])[:, None] / 2 + EPS).all()
        rs["yaw_only"].append(v)
    np.savez(LOCAL / "regret.npz", ids=sub.index, **rs)
    rows = []
    daily = []
    repeated = {}
    for variant, values in rs.items():
        arr = np.stack(values)
        count = 0
        for s, z in zip([*SEEDS, 0], [*arr, arr]):
            data = z.reshape(-1, len(sub), 121)
            means = []
            fractions = []
            dates = []
            for d in DAYS:
                v = data[:, sub.day == d, :]
                means.append(v.mean())
                fractions.append((v > 1).mean())
                if v.max() > 1:
                    dates.append(d)
                daily.append(
                    dict(
                        variant=variant,
                        seed=s,
                        day=d,
                        starts=v.shape[1],
                        cells=v.size,
                        above=int((v > 1).sum()),
                        mean=v.mean(),
                        maximum=v.max(),
                    )
                )
            if s and len(dates) >= 2:
                count += 1
            rows.append(
                dict(
                    variant=variant,
                    seed=s,
                    mean=np.mean(means),
                    fraction=np.mean(fractions),
                    maximum=data.max(),
                    days=" ".join(map(str, dates)) or "none",
                    n_days=len(dates),
                )
            )
        repeated[variant] = count >= 2
    pd.DataFrame(rows).to_csv(OUT / "value.csv", index=False)
    pd.DataFrame(daily).to_csv(OUT / "value_daily.csv", index=False)
    return repeated


def route(w, repeated):
    delta = (w.loc["Q"] - w.loc[["H0", "H"]].max()) * 100
    relative = bool(delta.loc[1.0] >= 5 and delta.loc[1.5] >= 0)
    absolute = {
        k: bool(w.loc[k, 1.0] >= 0.8 and w.loc[k, 1.5] >= 0.7) for k in ["H0", "H", "Q"]
    }
    if not repeated["yaw_only"]:
        action = "robust_offset_roll" if repeated["raw"] else "multistage"
    elif relative and absolute["Q"]:
        action = "joint"
    elif absolute["H0"] or absolute["H"]:
        action = "H0" if absolute["H0"] else "H"
    else:
        action = "robust_ensemble"
    return dict(
        delta_pp=delta.tolist(),
        relative=relative,
        absolute=absolute,
        repeated=repeated,
        route=action,
        retain="N",
    )


if __name__ == "__main__":
    _, t, x, paths = frozen()
    w = discriminate(x, t, paths)
    result = route(w, value(x, t, paths))
    print(result)
    (OUT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    config = dict(
        plan="8d86a44",
        baseline="53e71ef",
        seeds=SEEDS,
        scales=SCALES,
        sources=SOURCES,
        readouts=READINGS,
        dt=0.2,
        mode=3,
        blocks=12,
        assignments=4096,
        tie=EPS,
        absolute=[0.8, 0.7],
        margin_pp=5,
        targets_deg=[0, 30, 0.25],
        roll_penalty=0.25,
        strict_regret_deg=1,
        min_days=2,
        min_seeds=2,
    )
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
