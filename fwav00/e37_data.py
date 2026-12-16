"""Recover only the original registered training blocks, in E21 order."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import records
import study
from e21_run import load, OUT as E21
from e27_solve import metadata, DAYS

LOCAL = Path("/home/zn/fwav00-e37")
OUT = Path(__file__).resolve().with_name("diagnostics_e37")
same = np.testing.assert_array_equal


def lock(name, **items):
    dest = LOCAL / (name + ".npz")
    if dest.exists():
        with np.load(dest) as f:
            same(sorted(f.files), sorted(items))
            for k, v in items.items():
                same(f[k], v)
    else:
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, **items)
        tmp.chmod(0o400)
        tmp.replace(dest)


def read(name):
    with np.load(LOCAL / (name + ".npz")) as f:
        return dict(f)


def restore(df, t, x, ev):
    cfg = json.loads((E21 / "identity.json").read_text())
    assert records.ID == cfg["dataset"] == "trajectory_v3_september_expanded"
    entry = yaml.safe_load(
        (records.ROOT / "configs/data/trajectory_dataset_registry.yaml").read_text()
    )["datasets"][records.ID]
    assert entry["manifest_sha256"] == cfg["manifest"]
    manifest = json.loads((records.DATA / entry["manifest_path"]).read_text())
    assert manifest["artifact_sha256"]["samples_train.parquet"] == cfg["train"]
    mapping = pd.read_csv(E21.parent / "diagnostics_e16/flights.csv").set_index(
        "log_id", verify_integrity=True
    )
    assert set(mapping.index) == set(manifest["split_contract"]["assignments"]["train"])
    flights = list(records.flights())
    assert len(flights) == cfg["logs"] == 41 and set(mapping.index) == {
        f[1] for f in flights
    }
    for date, name, _, info, _ in flights:
        row = mapping.loc[name]
        assert row.day == pd.Timestamp(date).day and row.fw == info["fw"]
        assert row.sha256 == manifest["source"]["ulog_sha256"][name]
    blocks = study.prepare(flights)
    columns = [0, 1, 2, 3, 4, 8, 9, 10]
    count = 0
    for i, b in enumerate(blocks):
        r = mapping.loc[b.flight]
        if r.flight == 26:
            continue
        ks = np.flatnonzero(study.forward(b.x[5:-10])) + 5
        g = df[df.block == i]
        same(g.k, ks)
        assert (
            (g.day == r.day).all()
            and (g.fid == r.flight).all()
            and (g["mode"] == b.mode).all()
        )
        if len(g):
            a = b.x[ks[:, None] + np.arange(-5, 11)][:, :, columns]
            a[:, :, 4] -= a[:, 5:6, 4].copy()
            same(a, t[g.index])
        count += len(g)
    assert count == len(df)
    tapes = np.full((len(x), 21, 8), np.nan)
    for i, r in enumerate(ev.itertuples()):
        b = blocks[r.block]
        assert (b.flight, b.date, b.mode, b.t[r.k]) == (r.flight, r.date, 3, r.us)
        part = b.x[r.k - 5 : r.k + 16][:, columns]
        same(b.t[r.k - 5 : r.k + 16], r.us + 200000 * np.arange(-5, len(part) - 5))
        part[:, 4] -= part[5, 4]
        same(part[:16], t[r.idx])
        tapes[i, : len(part)] = part
    return tapes


def main():
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    df, t, x, sub = metadata()
    ev = load("data")[2].loc[x.index]
    for k in ("day", "fid", "idx", "mode", "sign"):
        same(x[k], ev[k])
    for k in ("block", "k"):
        same(ev[k], df.loc[x.idx, k])
    with np.load(LOCAL.with_name("fwav00-e33") / "support.npz") as sup:
        same(sup["origin"], sub.index)
        assert sup["keep"].all()
        for k in ("day", "idx", "fid", "sign"):
            same(sub[k], sup[k])
    assert len(x) == 247 and len(sub) == 147 and set(x.day) == set(DAYS)
    tapes = (
        read("data")["t"] if (LOCAL / "data.npz").exists() else restore(df, t, x, ev)
    )
    same(tapes[:, :16], t[x.idx])
    full = np.isfinite(tapes).all((1, 2))
    lock(
        "data",
        origin=x.index,
        t=tapes,
        full=full,
        **{k: ev[k] for k in ["idx", "fid", "day", "block", "k", "us", "sign"]},
        S=x.S,
    )
    print(
        x.assign(full=full, ready=full & x.S)
        .groupby("day")[["full", "S", "ready"]]
        .sum()
    )


if __name__ == "__main__":
    main()
