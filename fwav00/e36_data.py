"""Read mixed caches here. Release N, observations and outcomes separately."""
import numpy as np
import pandas as pd
from e28_fit import LOCAL as E28
from e30_eval import dataset
from e32_eval import CAL
from e33_plan import selected, calibration, E32, read, directed, CENTERS, DAYS
from e33_replay import LOCAL as E33, OUT as REF, actions, same

LOCAL = E33.with_name("fwav00-e36")
OUT = REF.with_name("diagnostics_e36")
GOALS = CENTERS[:, None] + [-4.0, 4.0]
MODES = ("offset", "raw")


def lock(name, **items):
    path = LOCAL / f"{name}.npz"
    if path.exists():
        with np.load(path) as f:
            same(sorted(f.files), sorted(items))
            for key, v in items.items():
                same(f[key], v)
    else:
        with path.open("xb") as f:
            np.savez(f, **items)
        path.chmod(0o400)


def archive(name):
    return read(LOCAL / f"{name}.npz")


def banks():
    models = {}
    for d in DAYS:
        b = read(E32 / f"bank{d}.npz")
        fit = read(E28 / f"fit{d}.npz")
        for key in ("origin", "idx", "days", "p"):
            same(b[key], fit[key])
        same(b["inc"][1, :, 1], fit["w"])
        same(b["q"], fit["roll"])
        p, x = b["p"], fit["x"]
        sd = np.sqrt(p @ ((x - p @ x) ** 2))
        models[d] = dict(x=x, p=p, sd=sd, roll=b["q"], A=b["inc"][0, :, 1], R=fit["w"])
    return models


def split(paths, f, y, sign):
    # No operation on any time beyond index 1 except the N forecast.
    n = directed(paths[:, 0, :, 9], sign[:, None, None])
    early = directed(paths[:, :, [0, 18], 1], sign[:, None, None, None])
    shift = (y[:, 1] - f[1:, :, 1]).transpose(1, 0, 2)
    raw = early[:, 1:].copy()
    return n, early[:, 0].copy(), raw + shift[:, :, None], raw


def main():
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    t, x, sub = selected()
    assert len(sub) == 147 and sub.fid.nunique() == 30 and (sub["mode"] == 3).all()
    assert 26 not in set(sub.fid)
    same(sub.groupby("day").size(), [11, 1, 44, 24, 34, 25, 8])
    calibration(t, x)
    models = banks()
    for d in DAYS:
        r = x[x.day != d]
        cal = read(CAL / f"cal{d}.npz")
        sign = r.sign.to_numpy()[:, None]
        same(
            models[d]["x"],
            directed(t[r.idx, 7, :5], sign) - directed(cal["paths"][:, 1], sign),
        )
    _, _, p, _, f, y, idx, _ = dataset()
    same(idx, np.arange(147))
    same(sub.index, p["origin"][idx])
    for key in ("idx", "day", "sign", "fid"):
        same(sub[key], p[key][idx])
    data = pd.concat([pd.read_pickle(E33 / f"paths{d}.pkl") for d in DAYS])
    assert len(data) == 15876
    for key in ("idx", "day", "sign", "fid"):
        same(data[key], sub.loc[data.origin, key])
    data = data.set_index(["origin", "seed", "leaf"], verify_integrity=True)
    order = pd.MultiIndex.from_product([sub.index, [0, 17, 29, 43], range(27)])
    paths = np.stack(data.loc[order, "path"]).reshape(147, 4, 27, 10, 5)
    for i in sub.idx:
        h = t[i, :6]
        u = actions(h)
        same(u[:18, :2], np.broadcast_to(u[0, :2], (18, 2, 3)))
        same(u[18:, :2], np.broadcast_to(u[18, :2], (9, 2, 3)))
        same(u[[0, 9, 18], :2, 0], h[5, 5] * np.array([[1, 0.5], [1, 0.5], [1, 1]]))
        assert len(np.unique(u[:, :3], axis=0)) == 3
    err = 0.0
    for a, b in [(0, 18), (18, 27)]:
        group = paths[:, :, a:b, :2]
        for leaf in (a, b - 1):
            ref = paths[:, :, leaf : leaf + 1, :2]
            np.testing.assert_allclose(
                group, np.broadcast_to(ref, group.shape), atol=1e-5, rtol=1e-5
            )
            err = max(err, abs(group - ref).max())
    sign = sub.sign.to_numpy()
    normal = split(paths, f, y, sign)
    with np.load(E33 / "plans.npz") as plan:
        same(plan["origin"], sub.index)
        same(plan["n"], normal[0])
    lock(
        "forecast",
        origin=sub.index,
        day=sub.day,
        n=normal[0],
        ref=normal[1],
        prefix_error=err,
    )
    lock("visible", offset=normal[2], raw=normal[3])
    # Strip future states from every scoring source, retaining N predictions.
    paths[:, 1:, :, 2:] = np.nan
    f = f.copy()
    y = y.copy()
    f[1:, :, 2:] = np.nan
    y[:, 2:] = np.nan
    masked = split(paths, f, y, sign)
    for left, right in zip(normal, masked):
        same(left, right)
    lock("masked", n=masked[0], ref=masked[1], offset=masked[2], raw=masked[3])
    print("Aligned", len(data), "paths. Max shared native discrepancy", err)


def outcomes():
    chosen = archive("feedback")
    z = archive("forecast")
    same(chosen["origin"], z["origin"])
    _, _, p, _, f, y, idx, _ = dataset()
    same(p["origin"][idx], z["origin"])
    with np.load(E33 / "ends.npz") as ends:
        same(ends["origin"], z["origin"])
        shift = (y[idx, 9] - f[1:, idx, 9]).transpose(1, 0, 2)
        same(shift, ends["shift"])
        raw = ends["raw"]
    from e33_plan import endpoints

    _, _, sub = selected()
    same(raw, endpoints(sub, [17, 29, 43]))
    return dict(offset=raw + shift[:, :, None], raw=raw)


if __name__ == "__main__":
    main()
