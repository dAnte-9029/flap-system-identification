"""Run locked fold rules on three separately observed streams."""
import numpy as np
import pandas as pd
from e41_fit import bank, stop, outcomes, METHODS, EPS, GRID
from e41_replay import OUT, DAYS, read, save, same
from e39_lock import inputs
from e38_replay import get

LABELS = "B" + METHODS
MODES = ("offset", "raw", "N")


def locked():
    a = read("parameters")
    same(a["days"], DAYS)
    assert a["methods"] == METHODS
    for i, d in enumerate(DAYS):
        f = read(f"grid{d}")
        assert set(f["day"]) <= set(DAYS) - {d}
        same(a["theta"][i], GRID[f["chosen"]])
    return a


def evaluate(mode, theta, day, policy, y, fact, raw):
    seeds = [0] if mode == "N" else [1, 2, 3]
    n = get("common")["n"]
    exits = []
    hits = []
    windows = []
    errors = []
    for i, d in enumerate(day):
        b = policy["b"][i]
        base = bank(n[i], b)
        rules = theta[list(DAYS).index(d)]
        for seed in seeds:
            z = bank(raw[i, seed], b)
            if mode != "raw":
                z = z + (y[i] - fact[i, seed])
            r, f = stop(base, z[:, 5], rules)
            r = np.vstack([b % 6, r])
            hit, w, err = outcomes(z, r, f)
            exits.append(r + 5)
            hits.append(hit)
            windows.append(w)
            errors.append(err)
    r, hit, w = [
        np.array(v).reshape(len(day), len(seeds), 5, 42) for v in (exits, hits, windows)
    ]
    err = np.array(errors).reshape(len(day), len(seeds), 4)
    assert hit[:, :, 0].size == (6006 if mode == "N" else 18018)
    if mode != "N":
        old = get(mode)
        for k, l in enumerate("BZ"):
            same(r[:, :, k], old[l])
            same(hit[:, :, k], old[l + "Y"])
            same(w[:, :, k], old[l + "W"])
    save(mode, r=r, y=hit, w=w, mse=err)
    values = {}
    for j, l in enumerate(LABELS):
        values[l + "_S"] = hit[:, :, j].mean((1, 2))
        values[l + "_J"] = (w[:, :, j, ::2] & w[:, :, j, 1::2]).mean((1, 2))
        if j:
            values[l + "_MSE"] = err[:, :, j - 1].mean(1)
        if l != "D":
            values["change_" + l] = (r[:, :, j] != r[:, :, -1]).mean((1, 2))
            values["gain_" + l] = (hit[:, :, -1] & ~hit[:, :, j]).mean((1, 2))
            values["loss_" + l] = (~hit[:, :, -1] & hit[:, :, j]).mean((1, 2))
    table = pd.DataFrame(values).groupby(day).mean()

    def aggregate(group):
        v = table.loc[group].mean().to_dict()
        best = "B" if v["B_S"] >= v["Z_S"] else "Z"
        g = v["D_S"] - v[best + "_S"]
        assert abs(g - v["gain_" + best] + v["loss_" + best]) <= EPS
        return dict(
            stream=mode,
            **v,
            best=best,
            G=g,
            D_I=v["D_S"] - v["I_S"],
            D_F=v["D_S"] - v["F_S"],
        )

    return (
        aggregate(DAYS),
        [dict(day=d, **aggregate([d])) for d in DAYS],
        [dict(removed=d, **aggregate([v for v in DAYS if v != d])) for d in DAYS],
    )


def main():
    a = locked()
    data = inputs()
    results = [evaluate(mode, a["theta"], *data) for mode in MODES]
    for name, items in zip(("summary", "daily", "deletions"), zip(*results)):
        frame = pd.DataFrame(sum(items, []) if name != "summary" else items)
        frame.to_csv(OUT / (name + ".csv"), index=False)
        if name == "summary":
            print(frame.T)


if __name__ == "__main__":
    main()
