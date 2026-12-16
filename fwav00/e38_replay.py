"""Reconstruct E37 S15, then check the full new library before planning."""
from itertools import product
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from e37_data import DAYS, read, same, load
from e37_replay import (
    plans,
    match,
    support,
    run,
    Library,
    Model,
    simulator,
    complete,
    SEEDS,
    directed,
)

LOCAL = Path("/home/zn/fwav00-e38")
OUT = Path(__file__).resolve().with_name("diagnostics_e38")
KEYS = list(product(range(3), (1, 2), range(5, 11)))


def save(key, **data):
    path = LOCAL / (key + ".npz")
    if path.exists():
        prior = get(key)
        assert prior.keys() == data.keys()
        for k, v in data.items():
            same(prior[k], v)
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    tmp.chmod(0o400)
    tmp.replace(path)


def get(key):
    with np.load(LOCAL / (key + ".npz")) as f:
        return dict(f)


def commands(h):
    u = np.tile(h[5, 5:], (36, 15, 1))
    for k, (a, q, r) in enumerate(KEYS):
        l = 2
        for j in range(1, 15):
            g = a if j < 3 else q if j < r else 0
            l += np.sign(g - l)
            u[k, j, 0] *= l / 2
    assert len(np.unique(u, axis=0)) == 36
    for k, (_, _, r) in enumerate(KEYS):
        same(u[k, :r], u[k // 6 * 6 + 5, :r])
    return u


def cohort():
    data, gate, old = map(read, ["data", "support", "choices"])
    same(gate["origin"], data["origin"])
    rows = np.flatnonzero(gate["keep"])
    assert (
        gate["formal"] and len(rows) == 143 and len(np.unique(data["fid"][rows])) == 30
    )
    same(old["origin"], data["origin"][rows])
    same(old["day"], data["day"][rows])
    assert set(old["day"]) == set(DAYS)
    return data, rows


@torch.inference_mode()
def replay(d):
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, rows = cohort()
    df, t, events = load("data")
    for key in ["idx", "fid", "day", "sign", "us", "block", "k"]:
        same(events.loc[data["origin"][rows], key], data[key][rows])
    rows = rows[data["day"][rows] == d]
    prior = read(f"paths{d}")
    same(rows, prior["rows"])
    cal = read(f"cal{d}")
    same(cal["rows"], np.flatnonzero(data["full"] & (data["day"] != d)))
    assert (
        len(cal["p"]) == dict(zip(DAYS, [215, 235, 171, 212, 188, 202, 217]))[d]
        and cal["valid"].all()
    )
    for other in set(DAYS) - {d}:
        p = cal["p"][data["day"][cal["rows"]] == other]
        np.testing.assert_allclose(p, 1 / (6 * len(p)), atol=1e-14, rtol=0)
    if (LOCAL / f"paths{d}.npz").exists():
        return
    fit = load(f"fit{d}")
    same(fit["train"], df.index[df.day != d])
    lib = Library(df.loc[fit["train"]], t)
    nets = [Model(fit, "N")]
    for s in SEEDS[1:]:
        assert complete(d, s)
        net = simulator(d, s, fit)
        del net.heads["D"]
        nets.append(net)
    shape = (len(rows), 4, 36)
    paths = np.empty((*shape, 15, 5))
    ids = np.empty((*shape, 14, 2), int)
    step = np.empty(shape, int)
    reason = np.empty(shape, "U10")
    for i, row in enumerate(rows):
        h = data["t"][row, :6]
        old = plans(h)
        same(match(lib, t, h, old)[1], prior["triple"][i])
        u = commands(h)
        for k, (a, q, r) in enumerate(KEYS):
            idx = 9 * a + 3 * q + (q if r == 10 else 0)
            if r in (6, 10):
                same(u[k], old[idx])
            for m, s in enumerate(SEEDS):
                if r in (6, 10):
                    v, ok = prior["paths"][i, m, idx], prior["step"][i, m, idx] < 0
                else:
                    v, ok = run(nets[m], s, h, u[k])
                paths[i, m, k] = v
                ids[i, m, k], (step[i, m, k], reason[i, m, k]) = support(
                    lib, fit["bounds"], h, u[k], v, ok
                )
        for k, (_, _, r) in enumerate(KEYS):
            np.testing.assert_allclose(
                paths[i, :, k, :r],
                paths[i, :, k // 6 * 6 + 5, :r],
                rtol=1e-5,
                atol=1e-5,
            )
    save(
        f"paths{d}",
        rows=rows,
        paths=paths,
        witness=ids,
        step=step,
        reason=reason,
        triple=prior["triple"],
    )
    print(d, len(rows), np.unique(reason, return_counts=True), flush=True)


def gate():
    data, rows = cohort()
    reports = []
    good = []
    n = []
    for d in DAYS:
        f = get(f"paths{d}")
        same(f["rows"], rows[data["day"][rows] == d])
        keep = (f["step"] < 0).all((1, 2))
        first = np.where(f["step"] < 0, 99, f["step"]).reshape(len(keep), -1).argmin(1)
        causes = [
            (s.flat[k], v.flat[k])
            for s, v, k in zip(f["step"], f["reason"], first)
            if s.flat[k] >= 0
        ]
        a = f["rows"][keep]
        reports.append(
            dict(
                day=d,
                S15=len(keep),
                kept=len(a),
                flights=len(set(data["fid"][a])),
                lost=len(causes),
                first=min(causes, default=(-1, "ok"))[0],
                **{
                    k: sum(v == k for _, v in causes)
                    for k in ("invalid", "bounds", "support")
                },
            )
        )
        good.extend(a)
        n.extend(directed(f["paths"][keep, 0], data["sign"][a, None, None, None]))
    table = pd.DataFrame(reports)
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "coverage.csv", index=False)
    passed = (
        len(good) >= 100
        and len(set(data["fid"][good])) >= 20
        and sum(table.kept > 0) >= 6
        and sum((table.kept >= 3) & (table.flights >= 2)) >= 5
    )
    print(table, passed)
    save(
        "common", origin=data["origin"][good], day=data["day"][good], n=n, passed=passed
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        replay(int(sys.argv[1]))
    else:
        gate()
