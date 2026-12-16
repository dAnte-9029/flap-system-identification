"""Construct bounded corrections and lock path and command support before scoring."""
import sys
from pathlib import Path
import numpy as np
import torch
from e21_support import U
from e38_replay import (
    KEYS,
    commands,
    get,
    read,
    same,
    load,
    DAYS,
    Model,
    Library,
    SEEDS,
    complete,
    simulator,
    run,
    support,
    match,
    plans,
)

LOCAL = Path("/home/zn/fwav00-e42")
OUT = Path(__file__).resolve().with_name("diagnostics_e42")
SPEC = np.array(
    [
        (l, a, q, r, k, s, l + s if 5 <= r + s <= 10 else -1)
        for l, (a, q, r) in enumerate(KEYS)
        for k in range(r + q + 1, 15 - q)
        for s in (1, -1)
    ]
)
LEAF, A, Q, R, K, SIGN, CONTROL = SPEC.T
MAIN = CONTROL >= 0
assert len(SPEC) == 252 and MAIN.sum() == 210


def store(name, **items):
    path = LOCAL / (name + ".npz")
    if path.exists():
        with np.load(path) as f:
            same(sorted(f.files), sorted(items))
            for k, v in items.items():
                same(v, f[k])
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **items)
    tmp.chmod(0o400)
    tmp.replace(path)


def library(h):
    old = commands(h)
    b = h[5, 5]
    new = old[LEAF].copy()
    for u, (_, a, q, r, k, s, c) in zip(new, SPEC):
        assert not u[k - 2 :, 0].any()
        u[k : k + q, 0] = s * b / 2
    assert len(np.unique(np.vstack([old, new]), axis=0)) == 288
    integral = lambda u: np.degrees(u[:, :, 0].sum(1) * 0.2)
    i, j = integral(old), integral(new)
    np.testing.assert_allclose(
        j - i[LEAF], np.degrees(0.1 * SIGN * Q * b), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(j[MAIN], i[CONTROL[MAIN]], atol=1e-12, rtol=0)
    return new


def segment(idx, t, u, q, k):
    # Same pattern for all starts k with the same q, direction and origin.
    ref = u[k - 1 : k + q + 1]
    for j in range(1, 10 - q):
        block = t[idx, 4 + j : 6 + j + q, 5:8]
        ok = (abs(block - ref) <= U).all((1, 2)) & (
            block[:, 1 : q + 1, 0] * u[k, 0] > 0
        ).all(1)
        if ok.any():
            return idx[ok.argmax()], j
    return -1, -1


def cohort():
    a = read("data")
    gate = read("support")
    common = get("common")
    same(gate["origin"], a["origin"])
    rows = np.flatnonzero(gate["keep"])
    same(rows, np.flatnonzero(a["S"] & a["full"]))
    same(common["origin"], a["origin"][rows])
    same(common["day"], a["day"][rows])
    assert gate["formal"] and common["passed"] and len(set(a["fid"][rows])) == 30
    same(np.unique(common["day"], return_counts=True)[1], [10, 1, 43, 23, 33, 25, 8])
    return a, rows


@torch.inference_mode()
def replay(d):
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    a, rows = cohort()
    rows = rows[a["day"][rows] == d]
    old = get(f"paths{d}")
    same(old["rows"], rows)
    assert (old["step"] < 0).all()
    df, t, ev = load("data")
    for key in ["idx", "day", "fid", "us", "block", "k", "sign"]:
        same(a[key][rows], ev.loc[a["origin"][rows], key])
    fit = load(f"fit{d}")
    same(fit["train"], df.index[df.day != d])
    train = df.loc[fit["train"]]
    lib = Library(train, t)
    idx = train.index[train["mode"] == 3].to_numpy()
    nets = [Model(fit, "N")]
    for seed in SEEDS[1:]:
        assert complete(d, seed)
        net = simulator(d, seed, fit)
        del net.heads["D"]
        nets.append(net)
    for z, row in enumerate(rows):
        key = f"row{row}"
        if (LOCAL / (key + ".npz")).exists():
            continue
        h = a["t"][row, :6]
        same(match(lib, t, h, plans(h))[1], old["triple"][z])
        us = library(h)
        paths = np.empty((4, 252, 15, 5))
        witnesses = np.empty((4, 252, 14, 2), int)
        steps = np.empty((4, 252), int)
        reasons = np.empty((4, 252), "U10")
        blocks = []
        found = {}
        maximum = 0.0
        for l, u in enumerate(us):
            k, q, s = K[l], Q[l], SIGN[l]
            if (q, s) not in found:
                found[q, s] = segment(idx, t, u, q, k)
            blocks.append(found[q, s])
            for m, seed in enumerate(SEEDS):
                v, ok = run(nets[m], seed, h, u)
                ref = old["paths"][z, m, LEAF[l], :k]
                np.testing.assert_allclose(
                    v[:k], ref, rtol=1e-5, atol=1e-5, equal_nan=False
                )
                maximum = max(maximum, abs(v[:k] - ref).max())
                paths[m, l] = v
                witnesses[m, l], (steps[m, l], reasons[m, l]) = support(
                    lib, fit["bounds"], h, u, v, ok
                )
        store(
            key,
            row=row,
            origin=a["origin"][row],
            paths=paths,
            witness=witnesses,
            step=steps,
            reason=reasons,
            block=blocks,
            max_prefix=maximum,
        )
        print(d, z + 1, len(rows), flush=True)


def lock():
    a, rows = cohort()
    step = []
    block = []
    maximum = []
    for row in rows:
        with np.load(LOCAL / f"row{row}.npz") as f:
            assert f["row"] == row and f["origin"] == a["origin"][row]
            same(f["step"] < 0, f["reason"] == "ok")
            step.append((f["step"] < 0).all(0))
            block.append(f["block"][:, 0] >= 0)
            maximum.append(f["max_prefix"])
    store("mask", rows=rows, spec=SPEC, step=step, block=block, max_prefix=max(maximum))
    print(len(rows), np.sum(step), np.sum(block), max(maximum))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        replay(int(sys.argv[1]))
    else:
        lock()
