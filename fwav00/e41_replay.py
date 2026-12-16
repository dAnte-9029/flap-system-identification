"""Fold-local N replay. No P data, test policies or prior eligibility masks."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from e37_data import DAYS, load, same, LOCAL as E37
from e37_replay import Model, Library, match, plans, run, support, directed
from e38_replay import commands

LOCAL = Path("/home/zn/fwav00-e41")
OUT = Path(__file__).resolve().with_name("diagnostics_e41")


def save(name, **arrays):
    dest = LOCAL / (name + ".npz")
    if dest.exists():
        old = read(name)
        same(sorted(old), sorted(arrays))
        for k, v in arrays.items():
            same(old[k], v)
        return
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.chmod(0o400)
    tmp.replace(dest)


def read(name):
    with np.load(LOCAL / (name + ".npz")) as f:
        return dict(f)


def fold(d):
    df, t, ev = load("data")
    fit = load(f"fit{d}")
    same(fit["train"], df.index[df.day != d])
    train = df.loc[fit["train"]]
    assert 26 not in set(df.fid) and set(train.day) == (set(DAYS) - {d}) | {14}
    with np.load(E37 / f"cal{d}.npz") as cal:
        rows = cal["rows"]
        assert (
            cal["valid"].all()
            and len(rows) == dict(zip(DAYS, [215, 235, 171, 212, 188, 202, 217]))[d]
        )
    with np.load(E37 / "data.npz") as data:
        same(rows, np.flatnonzero(data["full"] & (data["day"] != d)))
        meta = {
            k: data[k][rows]
            for k in ("origin", "idx", "day", "fid", "us", "sign", "block", "k")
        }
        history = data["t"][rows, :6].copy()
    events = ev.loc[meta["origin"]]
    assert (events["mode"] == 3).all() and set(meta["day"]) == set(DAYS) - {d}
    for k in meta:
        if k != "origin":
            same(events[k], meta[k])
    for k in ("day", "fid", "block", "k"):
        same(train.loc[meta["idx"], k], meta[k])
    same(t[meta["idx"], :6], history)
    same(np.sign(history[:, 5, 5]), meta["sign"])
    return train, t, fit, history, dict(rows=rows, **meta)


@torch.inference_mode()
def replay(d):
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, t, fit, history, meta = fold(d)
    if (LOCAL / f"replay{d}.npz").exists():
        frozen = read(f"replay{d}")
        for k, v in meta.items():
            same(frozen[k], v)
        return
    lib = Library(train, t)
    net = Model(fit, "N")
    count = len(history)
    triples = np.full((count, 3), -1)
    paths = np.full((count, 36, 15, 5), np.nan)
    witness = np.full((count, 36, 14, 2), -1)
    reasons = np.full((count, 36), "initial", dtype="U10")
    steps = np.zeros((count, 36), int)
    for i, h in enumerate(history):
        _, triple = match(lib, t, h, plans(h))
        if triple is None:
            continue
        triples[i] = triple
        for k, u in enumerate(commands(h)):
            v, valid = run(net, 0, h, u)
            paths[i, k] = v
            witness[i, k], (steps[i, k], reasons[i, k]) = support(
                lib, fit["bounds"], h, u, v, valid
            )
    keep = (steps < 0).all(1)
    for k in range(36):
        r = 5 + k % 6
        np.testing.assert_allclose(
            paths[keep, k, :r], paths[keep, k // 6 * 6 + 5, :r], rtol=1e-5, atol=1e-5
        )
    assert (witness[keep] >= 0).all()
    n = directed(paths[keep], meta["sign"][keep, None, None, None])
    save(
        f"replay{d}",
        **meta,
        keep=keep,
        steps=steps,
        reasons=reasons,
        paths=paths,
        triple=triples,
        witness=witness,
        n=n,
    )
    print(d, len(train), count, sum(keep), sum(triples[:, 0] >= 0) * 36, flush=True)


def coverage():
    info = []
    for d in DAYS:
        f = read(f"replay{d}")
        steps = f["steps"]
        first = np.where(steps < 0, 99, steps).argmin(1)
        reason = f["reasons"][np.arange(len(first)), first]
        for h in sorted(set(DAYS) - {d}):
            ix = f["day"] == h
            selected = ix & f["keep"]
            counts = {
                k: int(sum(ix & (reason == k)))
                for k in ("initial", "invalid", "bounds", "support")
            }
            assert sum(counts.values()) + sum(selected) == sum(ix)
            info.append(
                dict(
                    fold=d,
                    day=h,
                    rows=sum(ix),
                    kept=sum(selected),
                    flights=len(set(f["fid"][selected])),
                    paths=36 * (sum(ix) - counts["initial"]),
                    **counts,
                )
            )
    table = pd.DataFrame(info)
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "coverage.csv", index=False)
    days = table.groupby("fold").kept.apply(lambda a: sum(a > 0))
    save("coverage", folds=days.index.to_numpy(), days=days.values)
    print(table.groupby("fold").sum())


if __name__ == "__main__":
    if len(sys.argv) > 1:
        replay(int(sys.argv[1]))
    else:
        coverage()
