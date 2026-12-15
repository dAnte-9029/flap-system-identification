"""Enumerate blocked assignments with one visible outcome per start."""
import json
import numpy as np
import pandas as pd
from e25_design import ROOT, LOCAL, OUT, DAYS, SEEDS, L

EPS = 1e-9


def assign(n):
    bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    return np.stack([2 * bits - 1, 1 - 2 * bits], axis=-1).reshape(2**n, 2 * n)


def score(a, visible, c, dn, dp):
    q = 2 * a[:, :, None] * (visible - c)
    gap = dn - dp
    centered = q - (dn + dp) / 2
    changes = lambda z: np.diff(z, axis=-1, prepend=0.0)
    return dict(
        endpoint=(gap[:, -1] * centered[:, :, -1]).sum(1),
        time=(changes(gap) * changes(centered)).sum((1, 2)),
    )


def residuals():
    x = pd.read_pickle(ROOT / "events.pkl")
    truth = np.load(ROOT / "truth.npy")
    f = {}
    for d in DAYS:
        for r in pd.read_pickle(ROOT / f"paths{d}.pkl").itertuples():
            if r.kind in ("NF", "PF"):
                f[r.origin, r.seed] = r.path[:, 4].astype(float)

    def get(ids, s):
        rows = []
        for i in ids:
            y = truth[x.index.get_loc(i), :, 4]
            fp = np.mean([f[i, k] for k in SEEDS if k != s], 0)
            rows.append(np.degrees(y - (f[i, 0] + fp) / 2) * x.at[i, "sign"])
        return np.stack(rows)

    return get


def simulate():
    jobs = pd.read_pickle(LOCAL / "templates.pkl")
    residual = residuals()
    rows = []
    for job in jobs:
        name = job["name"]
        with np.load(LOCAL / (name + ".npz")) as z:
            ids, c, dn, dp, other = [z[k] for k in ("ids", "c", "dn", "dp", "other")]
        a = assign(job["blocks"])
        e = residual(ids, job["held"])
        for scale in [1.0, 1.5] if job["held"] else [1.0]:
            for truth, d in [("N", dn), ("P" if job["held"] else "G", other)]:
                visible = c + scale * e + a[:, :, None] * d / 2
                scores = score(a, visible, c, dn, dp)
                np.savez(
                    LOCAL / f"{name}_{scale}_{truth}.npz",
                    a=a,
                    visible=visible,
                    **scores,
                )
                for readout, value in scores.items():
                    if readout == "endpoint" and job["group"] == "common":
                        continue
                    assert np.isfinite(value).all()
                    signed = value if truth == "N" else -value
                    correct = int(sum(signed > EPS))
                    ties = int(sum(abs(value) <= EPS))
                    rows.append(
                        dict(
                            **job,
                            scale=scale,
                            truth=truth,
                            readout=readout,
                            assignments=len(a),
                            correct=correct,
                            ties=ties,
                            tie_rate=ties / len(a),
                            rate=(correct + ties * 0.5) / len(a),
                        )
                    )
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "scenarios.csv", index=False)
    summary = []
    for keys, g in results.groupby(["group", "pair", "readout", "scale"]):
        weak = g[g.rate == g.rate.min()]
        assert len(g) == (2 if keys[0] == "reference" else 6)
        summary.append(
            dict(
                zip(["group", "pair", "readout", "scale"], keys),
                blocks=g.blocks.iloc[0],
                days=g.days.iloc[0],
                W=g.rate.min(),
                weakest="/".join(f"{r.truth}-{r.held}" for r in weak.itertuples()),
            )
        )
    w = pd.DataFrame(summary)
    w.to_csv(OUT / "worst.csv", index=False)
    return w


def decide(w):
    tab = w.set_index(["group", "pair", "readout", "scale"])

    def rate(group, pair, readout, scale):
        return float(tab.loc[(group, pair, readout, scale), "W"])

    def covered(group):
        g = w[w.group == group]
        return bool(len(g) and g.blocks.min() == 12 and g.days.min() >= 4)

    def both(group, pair, readout):
        return np.array([rate(group, pair, readout, l) for l in (1, 1.5)])

    end = both("main", "BA", "endpoint")
    time = both("main", "BA", "time")
    delta = (time - end) * 100
    advantage = "insufficient"
    accepted = []
    if covered("main"):
        if delta[0] >= 5 and delta[1] >= 0:
            advantage = "time"
        if delta[0] <= -5 and delta[1] <= 0:
            advantage = "endpoint"
        for label, v in [("endpoint", end), ("time", time)]:
            if all(v >= [0.8, 0.7]):
                accepted.append(label)
    extras = []
    if covered("common"):
        base = both("common", "BA", "time")
        for pair in ["LB", "HB"]:
            v = both("common", pair, "time")
            if all(v >= [0.8, 0.7]) and v[0] - base[0] >= 0.05 and v[1] >= base[1]:
                extras.append(pair)
    if accepted:
        route = "BA-" + (advantage if advantage in accepted else accepted[0])
    elif extras:
        route = max(extras, key=lambda pair: rate("common", pair, "time", 1.5))
    elif not covered("main"):
        route = "coverage"
    elif max(end[0], time[0]) >= 0.8:
        route = "residual_transfer"
    elif not covered("reference"):
        route = "reference_coverage"
    elif w[w.group == "reference"].W.max() >= 0.8:
        route = "robust_decisions"
    else:
        route = "observation_or_input"
    return dict(
        main_coverage=covered("main"),
        common_coverage=covered("common"),
        delta_pp=delta.tolist(),
        advantage=advantage,
        eligible=accepted + extras,
        route=route,
        retain="N",
    )


if __name__ == "__main__":
    config = dict(
        baseline="c2096f5",
        plan="10b998d",
        seeds=SEEDS,
        L=L,
        step_seconds=0.2,
        mode=3,
        blocks=12,
        min_days=4,
        min_gap_us=3200000,
        max_b_deg=4,
        scales=[1, 1.5],
        tie_deg2=EPS,
        thresholds=[0.8, 0.7],
        margin=0.05,
        torch_threads=1,
    )
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    w = simulate()
    result = decide(w)
    print(result)
    (OUT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
