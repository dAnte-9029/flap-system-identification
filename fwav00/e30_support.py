"""Extend the frozen four leaves once. No terminal costs are used for eligibility."""
import fcntl
import numpy as np
import pandas as pd
import torch
from e25_design import (
    frozen,
    MODELS,
    Library,
    point,
    valid,
    Model,
    simulator,
    history,
    command,
)
from e27_evaluate import inputs
from e27_solve import metadata, load, DAYS, E25, directed
from e29_run import commands, OLD, OUT as PREVIOUS, read, equal

LOCAL = OLD.with_name("fwav00-e30")
OUT = PREVIOUS.with_name("diagnostics_e30")


def lock(name, **data):
    path = LOCAL / (name + ".npz")
    if path.exists():
        prior = read(path)
        assert prior.keys() == data.keys()
        for key, value in data.items():
            equal(prior[key], value)
    else:
        with path.open("xb") as f:
            np.savez(f, **data)


def source():
    df, t, x, sub = metadata()
    check, trees, _, z, f, y = inputs()
    equal(sub.index, check.index)
    p = read(OLD / "prefix.npz")
    equal(p["origin"], sub.index)
    for key in ["day", "idx", "fid", "sign"]:
        equal(sub[key], p[key])
    equal(p["n"], z[0])
    equal(p["prefix"], trees[:, 0] // 16)
    equal(p["leaf"], 2 * p["prefix"] + trees[:, 0] % 2)
    return df, t, x, sub, p, z, f, y


@torch.inference_mode()
def extend(d, g, df, t, old):
    fit = load(f"fit{d}")
    equal(fit["train"], df.index[df.day != d])
    lib = Library(df.loc[fit["train"]], t)
    lo, hi = fit["bounds"]
    nets = {0: Model(fit, "N")}
    for m, s in MODELS[1:]:
        nets[s] = simulator(d, s, fit)
        del nets[s].heads["D"]
    rows = []
    for origin, r in g.iterrows():
        a = t[r.idx, :6]
        base = commands(a)
        u = base.copy()
        u[:, 6:, 0] = a[5, 5] / 2
        equal(u[:, :6], base[:, :6])
        np.testing.assert_allclose(
            (u - base)[:, :, 0].sum(1) * 0.2,
            a[5, 5] * np.array([0.4, 0.4, 0.4, -0.4]),
            atol=1e-12,
        )
        for m, s in MODELS:
            for leaf, cmd in enumerate(u, 4):
                prev = old[origin, m + "ALBH"[leaf - 4], s]
                assert prev.hits.all() and not prev.fail and not prev.outside
                if s == 0:
                    path, ok = nets[s].rollout((a[:, :5], a[:5, 5:]), 3, cmd)
                else:
                    path = (
                        nets[s]
                        .rollout(*history(a, 3), command(cmd))["P"][0]
                        .numpy()
                        .astype(float)
                    )
                    ok = len(path) == 10
                np.testing.assert_allclose(
                    path[:6], prev.path[:6], atol=1e-5, rtol=1e-5
                )
                donors = []
                for j in range(6, 10):
                    if j > len(path) or not valid(path[j - 1]):
                        donors.append(np.empty((0, 2), int))
                    else:
                        query = point(path[j - 1], path[j - 3], cmd[j], cmd[j - 1])
                        donors.append(lib.find(3, False, query))
                missing = next(
                    (j for j, ids in enumerate(donors, 6) if not len(ids)), -1
                )
                fail = not ok or not all(map(valid, path))
                outside = ((path[:, :4] < lo) | (path[:, :4] > hi)).any()
                rows.append(
                    dict(
                        origin=origin,
                        day=d,
                        fid=r.fid,
                        idx=r.idx,
                        mode=3,
                        sign=r.sign,
                        model=m,
                        seed=s,
                        leaf=leaf,
                        path=path,
                        donors=donors,
                        first=missing,
                        fail=fail,
                        outside=outside,
                        eligible=not (fail or outside or missing >= 0),
                    )
                )
    return pd.DataFrame(rows)


def main():
    LOCAL.mkdir(exist_ok=True, mode=0o700)
    guard = (LOCAL / "support.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    df, t, _, sub, p, z, _, _ = source()
    old = frozen()[-1]
    old.update(
        {
            (r.origin, r.kind, r.seed): r
            for r in pd.read_pickle(E25 / "L.pkl").itertuples()
        }
    )
    frames = []
    for d, g in sub.groupby("day"):
        dest = LOCAL / f"paths{d}.pkl"
        if not dest.exists():
            rows = extend(d, g, df, t, old)
            tmp = dest.with_suffix(".tmp")
            rows.to_pickle(tmp)
            tmp.replace(dest)
        rows = pd.read_pickle(dest)
        assert len(rows) == 16 * len(g) and (rows.day == d).all()
        frames.append(rows)
        print(d, len(rows), flush=True)
    data = pd.concat(frames, ignore_index=True)
    assert len(data) == 2352
    keyed = data.set_index(["origin", "model", "seed", "leaf"], verify_integrity=True)
    for key in ("idx", "fid", "day", "sign", "mode"):
        equal(data[key], sub.loc[data.origin, key])
    keep = data.groupby("origin").eligible.all().loc[sub.index].values
    lock("support", origin=sub.index, keep=keep, idx=sub.idx, day=sub.day, fid=sub.fid)
    cover = []
    losses = []
    for d, g in sub.groupby("day"):
        retained = g[g.index.isin(sub.index[keep])]
        cover.append(
            dict(
                day=d,
                original=len(g),
                starts=len(retained),
                flights=retained.fid.nunique(),
            )
        )
        for leaf in range(4, 8):
            q = data[(data.day == d) & (data.leaf == leaf)]
            losses.append(
                dict(
                    day=d,
                    leaf=leaf,
                    original=len(g),
                    lost_origins=q.loc[~q.eligible, "origin"].nunique(),
                    failed_paths=q.fail.sum(),
                    outside_paths=q.outside.sum(),
                    **{
                        f"first_missing_{j}": sum(q["first"] == j) for j in range(6, 10)
                    },
                )
            )
    pd.DataFrame(losses).to_csv(OUT / "losses.csv", index=False)
    pd.DataFrame(cover).to_csv(OUT / "coverage.csv", index=False)
    print(cover)
    extra = np.array(
        [
            [
                [
                    directed(keyed.at[(i, m, s, l), "path"], sub.at[i, "sign"])
                    for l in range(4, 8)
                ]
                for i in sub.index[keep]
            ]
            for m, s in MODELS
        ]
    )
    if keep.any():
        np.testing.assert_allclose(
            extra[:, :, :, :6], z[:, keep, :, :6], atol=1e-5, rtol=1e-5
        )
        lock("extra", origin=sub.index[keep], z=extra)


if __name__ == "__main__":
    main()
