"""E21 staged execution. The server directory is a single frozen run."""
import json
import pickle
import argparse
from e21_models import fit, Model
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import records
import study
from e20_events import recover, DAYS

LOCAL = Path("/home/zn/fwav00-e21")
OUT = Path(__file__).resolve().parent / "diagnostics_e21"
RAD = study.RAD


def save(name, obj):
    with (LOCAL / name).open("xb") as f:
        pickle.dump(obj, f, protocol=5)


def load(name):
    with (LOCAL / name).open("rb") as f:
        return pickle.load(f)


def recover_data():
    LOCAL.mkdir(mode=0o700)
    OUT.mkdir(exist_ok=True)
    assert records.ID == "trajectory_v3_september_expanded"
    entry = yaml.safe_load((records.ROOT / "configs/data/trajectory_dataset_registry.yaml").read_text())[
        "datasets"
    ][records.ID]
    flights = list(records.flights())
    manifest = json.loads((records.DATA / entry["manifest_path"]).read_text())
    mapping = pd.read_csv(OUT.parent / "diagnostics_e16/flights.csv").set_index(
        "log_id", verify_integrity=True
    )
    assert (
        set(mapping.index)
        == set(manifest["split_contract"]["assignments"]["train"])
        == {f[1] for f in flights}
    )
    for date, name, _, info, _ in flights:
        row = mapping.loc[name]
        assert (
            row.day == pd.Timestamp(date).day
            and row.sha256 == manifest["source"]["ulog_sha256"][name]
            and row.fw == info["fw"]
        )
    blocks = study.prepare(flights)
    ev, _, errors = recover(blocks, mapping)
    ev = ev[ev.day != 14].copy()
    ev["mid"] = (ev.U > 8) & (ev.U < 16)
    assert ev.groupby("day").size().tolist() == [91, 23, 105, 57, 74, 61, 38]
    assert ev[ev.mid].groupby("day").size().tolist() == [84, 19, 96, 54, 67, 57, 37]
    meta = []
    tapes = []
    for i, b in enumerate(blocks):
        row = mapping.loc[b.flight]
        if row.flight == 26:
            continue
        for k in np.flatnonzero(study.forward(b.x[5:-10])) + 5:
            meta.append((row.day, row.flight, i, k, b.mode))
            tapes.append(b.x[k - 5 : k + 11, :][:, [0, 1, 2, 3, 4, 8, 9, 10]])
    df = pd.DataFrame(meta, columns=["day", "fid", "block", "k", "mode"])
    ev["idx"] = df.set_index(["block", "k"]).index.get_indexer(
        pd.MultiIndex.from_frame(ev[["block", "k"]])
    )
    assert ev.idx.min() >= 0
    t = np.stack(tapes)
    np.testing.assert_allclose(t[ev.idx, 5, 5] / RAD, ev.U * ev.sign)
    t[:, :, 4] -= t[:, 5:6, 4].copy()
    save("data", (df, t, ev))
    cfg = dict(
        dataset=records.ID,
        manifest=entry["manifest_sha256"],
        train=manifest["artifact_sha256"]["samples_train.parquet"],
        logs=len(flights),
        errors=errors,
        windows=df.groupby("day").size().to_dict(),
    )
    print(cfg)
    (OUT / "identity.json").write_text(json.dumps(cfg, indent=2) + "\n")


def history(t):
    return t[:6, :5].copy(), t[:5, 5:].copy()


def simulate(model, t, mode, u, bounds):
    path, ok = model.rollout(history(t), mode, u)
    outside = ((path[:, :4] < bounds[0]) | (path[:, :4] > bounds[1])).any()
    return path, ok, outside


def train():
    df, t, ev = load("data")
    for d in DAYS:
        tr = df[df.day != d]
        assert 26 not in set(tr.fid)
        print(d, len(tr), flush=True)
        try:
            f = fit(tr, t[tr.index])
        except Exception as err:
            save(f"failure{d}", repr(err))
            raise
        save(f"fit{d}", f)
        print(f["loss"][0], f["loss"][-1], flush=True)
        facts = {}
        for m in "GN":
            model = Model(f, m)
            for row in ev[ev.day == d].itertuples():
                a = t[row.idx]
                u = a[5:15, 5:].copy()
                for kind in "FC":
                    if kind == "C":
                        u[:, 0] = u[0, 0]
                    facts[row.Index, m + kind] = simulate(model, a[:6], row.mode, u, f["bounds"])
                facts[row.Index, "O"] = (np.tile(a[5, :5], (10, 1)), True, False)
        save(f"facts{d}", facts)


def freeze():
    _, t, ev = load("data")
    rows = []
    training = []
    for d in DAYS:
        f = load(f"fit{d}")
        training.append(
            dict(
                day=d,
                n=len(f["train"]),
                updates=len(f["loss"]),
                first=f["loss"][0],
                last=f["loss"][-1],
                ranks="/".join(str(a["rank"]) for a in f["G"]),
                turn=f["G"][-1]["coef"][-1],
            )
        )
        for (origin, kind), (path, ok, out) in load(f"facts{d}").items():
            event = ev.loc[origin]
            err = (path - t[event.idx, 6:, :5])[:, [0, 4, 2]] / [RAD, RAD, 1]
            mse = np.r_[(err**2).mean(0), err[-1] ** 2] if ok else [np.nan] * 6
            rows.append(
                dict(
                    day=d,
                    origin=origin,
                    mid=event.mid,
                    kind=kind,
                    fail=int(not ok),
                    outside=int(out),
                    **dict(zip(["roll", "yaw", "tas", "roll2", "yaw2", "tas2"], mse)),
                )
            )
    data = pd.DataFrame(rows)
    save("errors", data)
    pd.DataFrame(training).to_csv(OUT / "training.csv", index=False)
    daily = []
    for sample, a in [("all", data), ("mid", data[data.mid])]:
        g = a.groupby(["kind", "day"])
        b = g[["roll", "yaw", "tas", "roll2", "yaw2", "tas2"]].mean()
        daily.append(
            np.sqrt(b)
            .assign(sample=sample, n=g.size(), fail=g.fail.sum(), outside=g.outside.sum())
            .reset_index()
        )
    pd.concat(daily).to_csv(OUT / "facts.csv", index=False)
    qual = []
    for m in "GN":
        F, C, O = [b.loc[k] for k in [m + "F", m + "C", "O"]]
        gain = (C - F)[["roll", "yaw"]].sum(axis=1)
        best = int(gain.index[gain >= gain.max() - 1e-9][0])
        q = dict(
            model=m,
            valid=len(F) == 7 and not a[a.kind.str.startswith(m)].fail.sum(),
            roll=F.roll.mean() < O.roll.mean() - 1e-9,
            yaw=F.yaw.mean() < O.yaw.mean() - 1e-9,
            yaw2=F.yaw2.mean() < O.yaw2.mean() - 1e-9,
            tas=np.sqrt(F.tas.mean()) <= 1.25 * np.sqrt(O.tas.mean()) + 1e-9,
        )
        passed = (
            all(list(q.values())[1:])
            and gain.mean() > 1e-9
            and (gain > 1e-9).sum() >= 6
            and gain.drop(best).mean() > 1e-9
        )
        qual.append(
            dict(
                **q,
                gain=gain.mean(),
                wins=(gain > 1e-9).sum(),
                best=best,
                rest=gain.drop(best).mean(),
                passed=passed,
            )
        )
    table = pd.DataFrame(qual)
    print(table.to_string())
    table.to_csv(OUT / "qualification.csv", index=False)
    save("frozen", table)
    for path in [
        LOCAL / "frozen",
        LOCAL / "data",
        LOCAL / "errors",
        *LOCAL.glob("fit*"),
        *LOCAL.glob("facts*"),
    ]:
        path.chmod(0o400)


def compare():
    from e21_support import Library, candidates, support

    load("frozen")
    df, t, ev = load("data")
    rows = []
    for d in DAYS:
        f = load(f"fit{d}")
        models = {m: Model(f, m) for m in "GN"}
        sub = ev[ev.mid & (ev.day == d)]
        sims = {
            r.Index: candidates(t[r.idx, :6].copy(), r.mode, models, f["bounds"])
            for r in sub.itertuples()
        }
        save(f"sims{d}", sims)
        lib = Library(df.loc[f["train"]], t)
        neighbors = {}
        for r in sub.itertuples():
            status, *neighbors_for_event = support(lib, t, t[r.idx, :6], r.mode, *sims[r.Index])
            neighbors[r.Index] = neighbors_for_event
            rows.append(dict(origin=r.Index, day=d, fid=r.fid, mode=r.mode, **status))
        save(f"donors{d}", neighbors)
    a = pd.DataFrame(rows).set_index("origin")
    save("support", a)
    print(a.groupby("day").sum())
    z = t[ev.idx, 6:8, 5] * ev.sign.values[:, None] / RAD
    observed = np.select([(z > 8).all(1), (abs(z) <= 8).all(1)], [0, 1], 2)
    assert [np.bincount(observed[ev.mid == flag], minlength=3).tolist() for flag in [True, False]] == [
        [335, 32, 47],
        [33, 0, 2],
    ]
    save("observed", pd.Series(observed, index=ev.index))


def summarize():
    from e21_score import score, summarize as aggregate, coverage, draw

    df, _, ev = load("data")
    a = load("support")
    scores = {}
    neighbors = {}
    for d in DAYS:
        neighbors.update(load(f"donors{d}"))
        for i, (_, paths) in load(f"sims{d}").items():
            if a.loc[i, "valid"]:
                scores[i] = score(paths, ev.loc[i, "sign"])
    result, curve = aggregate(a, scores, load("frozen").passed.all())
    save("scores", scores)
    save("result", (result, curve))
    print(result)
    cov = coverage(a, scores, df, neighbors, load("observed"), ev)
    cov.to_csv(OUT / "coverage.csv", index=False)
    print(cov[cov["mode"] == 0].iloc[:, :15].to_string())
    draw(OUT, cov, curve)


if __name__ == "__main__":
    stages = {fn.__name__: fn for fn in (train, freeze, compare, summarize)}
    stages["recover"] = recover_data
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()
