"""Open the recorded offsets only after the synthetic experiment is sealed."""
import json
import numpy as np
import pandas as pd
from e34_score import evaluate
from e35_main import MAIN
from e35_lock import READY, ENDS, LOCK, OUT, LOCAL, DAYS, same, geometry, freeze
from e35_solve import optimize


def direction(tests, daily):
    for sign in (1, -1):
        if (sign * tests.D > tests.threshold + 1e-9).all() and (
            sign * daily.D > 1e-9
        ).sum() >= 5:
            return sign
    return 0


def route(r, obs, sim, sign):
    eps = 1e-9
    if r > eps:
        return "independent_model"
    if r >= -eps:
        return "unresolved_R"
    bounds = [(obs.gain, obs.upper_gain), (sim.L_inf, sim.L_upper)]
    if any(hi < 1 / 21 - eps for lo, hi in bounds):
        return "remaining_turn"
    if any(lo <= 1 / 21 + eps for lo, hi in bounds):
        return "unresolved_bound"
    if sign == 1 and obs.D_obs > eps:
        return "early_motion"
    if sign == -1 and obs.M_obs > eps and obs.D_obs < -eps:
        return "transfer"
    return "repeated_conditions"


def main():
    daily = pd.read_csv(OUT / "daily.csv", float_precision="round_trip")
    tests = pd.read_csv(OUT / "stability.csv", float_precision="round_trip")
    with np.load(MAIN) as f:
        same(f["daily"], daily.to_numpy())
        same(f["tests"], tests.to_numpy())
    with np.load(READY) as f:
        days = f["day"]
        K = f["K"]
        weights = {name: f[name] for name in ("w0", "wN", "wP")}
        with np.load(ENDS) as old:
            same(f["origin"], old["origin"])
            raw = old["raw"]
            shifted = raw + old["shift"][:, :, None]
    scores = {}
    for mode, end in (("offset", shifted), ("raw", raw)):
        _, Y, geom = geometry(end, 8)
        with np.load(LOCK.parent / (mode + ".npz")) as old:
            same(old["F"], geom["F"])
            same(old["Y"], Y)
        f = geom["F"].mean(1)
        scores[mode] = (f, Y.mean(1), (weights["w0"] * f).sum() / 7)
    summary = []
    deletions = []
    conditions = []
    for name, w in weights.items():
        rows, _, leave, c = evaluate(name, w, days, scores)
        summary.extend(rows)
        deletions.extend(leave)
        conditions.extend(c)
    for name, data in (
        ("summary", summary),
        ("deletions", deletions),
        ("conditions", conditions),
    ):
        pd.DataFrame(data).to_csv(OUT / f"original_{name}.csv", index=False)
    margins = pd.DataFrame(conditions).groupby("weight").margin.min().to_dict()
    rows = []
    for d, k in zip(DAYS, K):
        i = days == d
        O = scores["offset"][0][i]
        base, n, p = [(w[i] * O).sum() for w in weights.values()]
        w, c = optimize(O, k)
        freeze(LOCAL / f"observed{d}.npz", w=w, **c)
        m = p - n
        info = c["value"] - p
        assert info >= -1e-10 and abs(m + info - (c["value"] - n)) < 1e-12
        rows.append(
            dict(
                day=d,
                F0=base,
                FN=n,
                FP=p,
                V=c["value"],
                M_obs=m,
                I_obs=info,
                D_obs=info - m,
                gain=c["value"] - base,
                upper_gain=c["upper"] - base,
            )
        )
    obs = pd.DataFrame(rows)
    obs.to_csv(OUT / "observed.csv", index=False)
    sign = direction(tests, daily)
    sim = daily.drop(columns=["day", "n", "K", "SE", "variance"]).mean()
    result = dict(
        **sim,
        SE=tests.SE[0],
        **obs.drop(columns="day").mean(),
        direction=sign,
        R=margins,
        route=route(margins["wP"], obs.mean(), sim, sign),
    )
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
