"""Frozen single-reset 15-step rollouts. No target or completion tests."""
import numpy as np
import pandas as pd
import torch
from e33_replay import (
    actions,
    match,
    Library,
    point,
    valid,
    Model,
    history,
    command,
    simulator,
    LOCAL as E33,
)
from e27_solve import ROOT as E24, LOCAL as E27, directed
from e24_train import complete
from e28_fit import weights
from e37_data import DAYS, LOCAL, read, lock, same, load

SEEDS = (0, 17, 29, 43)


def plans(h):
    base = actions(h)
    u = np.tile(h[5, 5:], (27, 15, 1))
    u[:, :10] = base
    level = 2 * base[:, 9, 0] / h[5, 5]
    for j in range(10, 15):
        level = np.maximum(level - 1, 0)
        u[:, j, 0] = h[5, 5] * level / 2
    assert (u[:, 11:, 0] == 0).all()
    return u


def run(net, s, h, u):
    if s:
        path = net.rollout(*history(h, 3), command(u))["P"][0].numpy().astype(float)
        ok = len(path) == 15
    else:
        path, ok = net.rollout((h[:6, :5], h[:5, 5:]), 3, u)
    v = np.full((15, 5), np.nan)
    v[: len(path)] = path
    return v, ok and all(map(valid, v))


def align(v, old):
    np.testing.assert_allclose(v[:10], old, atol=1e-5, rtol=1e-5, equal_nan=False)
    return abs(v[:10] - old).max()


def support(lib, bounds, h, u, path, ok):
    x = np.vstack([h[4:6, :5], path])
    ids = np.full((14, 2), -1)
    issues = []
    for j in range(15):
        if j and valid(x[j + 1]):
            query = point(x[j + 1], x[j - 1], u[j], u[j - 1])
            donors = lib.find(3, False, query)
            if len(donors):
                ids[j - 1] = donors[0]
            else:
                issues.append((j, "support"))
        if not valid(path[j]):
            issues.append((j, "invalid"))
        elif ((path[j, :4] < bounds[0]) | (path[j, :4] > bounds[1])).any():
            issues.append((j, "bounds"))
    if not ok:
        issues.append((14, "invalid"))
    return ids, min(issues) if issues else (-1, "ok")


def facts(d, data, nets):
    rows = np.flatnonzero(data["full"] & (data["day"] == d))
    old = pd.read_pickle(E24 / f"paths{d}.pkl").set_index(
        ["origin", "seed", "kind"], verify_integrity=True
    )
    paths = []
    flags = []
    errors = []
    for i in rows:
        t = data["t"][i]
        for s in SEEDS:
            path, ok = run(nets[s], s, t[:6], t[5:20, 5:])
            key = (data["origin"][i], s, "PF" if s else "NF")
            errors.append(align(path, old.at[key, "path"]))
            paths.append(path)
            flags.append(ok)
    lock(
        f"facts{d}",
        rows=rows,
        paths=np.array(paths).reshape(-1, 4, 15, 5),
        valid=np.array(flags).reshape(-1, 4),
        max_error=max(errors),
    )


def candidates(d, data, nets, lib, bounds, t):
    rows = np.flatnonzero(data["full"] & data["S"] & (data["day"] == d))
    old = pd.read_pickle(E33 / f"paths{d}.pkl").set_index(
        ["origin", "seed", "leaf"], verify_integrity=True
    )
    shape = (len(rows), 4, 27)
    paths = np.empty((*shape, 15, 5))
    ids = np.empty((*shape, 14, 2), int)
    step = np.empty(shape, int)
    reason = np.empty(shape, "U10")
    triples = []
    errors = []
    for z, i in enumerate(rows):
        h = data["t"][i, :6]
        u = plans(h)
        _, triple = match(lib, t, h, u)
        assert triple is not None
        triples.append(triple)
        for m, s in enumerate(SEEDS):
            for k, c in enumerate(u):
                key = (data["origin"][i], s, k)
                same(triple, old.at[key, "triple"])
                v, ok = run(nets[s], s, h, c)
                errors.append(align(v, old.at[key, "path"]))
                paths[z, m, k] = v
                ids[z, m, k], (step[z, m, k], reason[z, m, k]) = support(
                    lib, bounds, h, c, v, ok
                )
                assert (ids[z, m, k, :9] >= 0).all()
                assert step[z, m, k] < 0 or step[z, m, k] >= 10
    lock(
        f"paths{d}",
        rows=rows,
        paths=paths,
        witness=ids,
        triple=triples,
        step=step,
        reason=reason,
        max_error=max(errors),
    )


def calibrate(d, data, net):
    with np.load(E27 / f"cal{d}.npz") as old:
        ix = data["day"] != d
        same(old["origin"], data["origin"][ix])
        same(old["idx"], data["idx"][ix])
        rows = np.flatnonzero(ix & data["full"])
        prev = old["paths"][data["full"][ix]]
    assert set(data["day"][rows]) == set(DAYS) - {d}
    paths = []
    flags = []
    errors = []
    for i, b in zip(rows, prev):
        t = data["t"][i]
        path, ok = run(net, 0, t[:6], t[5:20, 5:])
        errors.append(align(path, b))
        paths.append(path)
        flags.append(ok)
    sign = data["sign"][rows, None, None]
    residual = directed(data["t"][rows, 6:, :5], sign) - directed(paths, sign)
    lock(
        f"cal{d}",
        rows=rows,
        valid=flags,
        residual=residual,
        p=weights(data["day"][rows]),
        max_error=max(errors),
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = read("data")
    df, t, _ = load("data")
    for d in DAYS:
        fit = load(f"fit{d}")
        same(fit["train"], df.index[df.day != d])
        nets = {0: Model(fit, "N")}
        for s in SEEDS[1:]:
            assert complete(d, s)
            nets[s] = simulator(d, s, fit)
            del nets[s].heads["D"]
        if not (LOCAL / f"facts{d}.npz").exists():
            facts(d, data, nets)
        if not (LOCAL / f"cal{d}.npz").exists():
            calibrate(d, data, nets[0])
        if not (LOCAL / f"paths{d}.npz").exists():
            candidates(
                d, data, nets, Library(df.loc[fit["train"]], t), fit["bounds"], t
            )
        z = read(f"paths{d}")
        print(d, len(z["rows"]), np.unique(z["reason"], return_counts=True), flush=True)


if __name__ == "__main__":
    main()
