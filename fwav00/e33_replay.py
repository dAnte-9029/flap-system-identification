"""Freeze common support before looking at any goal."""
from itertools import product
import numpy as np
import pandas as pd
import torch
from e21_support import U, Library, point
from e25_design import frozen, MODELS, Model, simulator, history, command, valid
from e30_support import LOCAL as E30, OUT as PREVIOUS, commands, directed, load
from e30_eval import dataset

LOCAL = E30.with_name("fwav00-e33")
OUT = PREVIOUS.with_name("diagnostics_e33")
REUSE = {0: 0, 18: 2, 26: 3, 1: 4, 19: 6, 25: 7}
same = np.testing.assert_array_equal


def lock(name, **data):
    file = LOCAL / (name + ".npz")
    if file.exists():
        with np.load(file) as saved:
            assert set(saved.files) == set(data)
            for k, v in data.items():
                same(saved[k], v)
    else:
        with file.open("xb") as stream:
            np.savez(stream, **data)


def actions(h):
    w = np.repeat(np.array(list(product(range(3), repeat=3))), [2, 3, 4], axis=1)
    levels = np.full((27, 10), 2)
    for j in range(1, 10):
        levels[:, j] = levels[:, j - 1] + np.sign(w[:, j - 1] - levels[:, j - 1])
    u = np.tile(h[5, 5:], (27, 10, 1))
    u[:, :, 0] *= levels / 2
    base = commands(h)
    half = base.copy()
    half[:, 6:, 0] = h[5, 5] / 2
    same(u[list(REUSE)], np.vstack([base, half])[list(REUSE.values())])
    for j, n in [(3, 3), (6, 9), (10, 27)]:
        assert len(np.unique(u[:, :j], axis=0)) == n
        same(u[:, :j], np.repeat(u[:: 27 // n, :j], 27 // n, axis=0))
    return u


def match(lib, t, h, u):
    ids = lib.find(3, True, point(h[5, :5], h[3, :5], u[0, 0], h[4, 5:]))[:, 0]
    ids = ids[t[ids, 5, 5] * h[5, 5] > 0]
    sets = [
        np.sort(ids[(abs(t[ids, 6:8, 5:] - c[1:3]) <= U).all((1, 2))]) for c in u[::9]
    ]
    triple = next((v for v in product(*sets) if len(set(v)) == 3), None)
    return sets, triple


def check(lib, h, c, path, bounds, ok):
    x = np.vstack([h[4:6, :5], path])
    witness = np.full((9, 2), -1)
    issues = []
    lo, hi = bounds
    for j in range(10):
        if j and valid(x[j + 1]):
            ids = lib.find(3, False, point(x[j + 1], x[j - 1], c[j], c[j - 1]))
            if len(ids):
                witness[j - 1] = ids[0]
            else:
                issues.append((j, "support"))
        if j >= len(path) or not valid(path[j]):
            issues.append((j, "invalid"))
            break
        if ((path[j, :4] < lo) | (path[j, :4] > hi)).any():
            issues.append((j, "bounds"))
    if not ok:
        issues.append((9, "invalid"))
    return witness, issues[0] if issues else (-1, "ok")


@torch.inference_mode()
def replay(d, g, df, t, old, ref):
    fit = load(f"fit{d}")
    same(fit["train"], df.index[df.day != d])
    lib = Library(df.loc[fit["train"]], t)
    nets = {0: Model(fit, "N")}
    for _, s in MODELS[1:]:
        nets[s] = simulator(d, s, fit)
        del nets[s].heads["D"]
    extra = pd.read_pickle(E30 / f"paths{d}.pkl").set_index(
        ["origin", "model", "seed", "leaf"], verify_integrity=True
    )
    rows = []
    for i, r in g.iterrows():
        h = t[r.idx, :6]
        u = actions(h)
        sets, triple = match(lib, t, h, u)
        for mi, (m, s) in enumerate(MODELS):
            paths = []
            for k, c in enumerate(u):
                if k in REUSE:
                    l = REUSE[k]
                    base = old[i, m + "ALBH"[l % 4], s]
                    assert base.hits.all() and not base.fail and not base.outside
                    path = base.path
                    if l >= 4:
                        rec = extra.loc[i, m, s, l]
                        assert rec.eligible and all(map(len, rec.donors))
                        same(
                            [rec.idx, rec.fid, rec.sign, rec.day, rec["mode"]],
                            [r.idx, r.fid, r.sign, d, 3],
                        )
                        path = rec.path
                        same(path[:6], base.path[:6])
                    same(directed(path, r.sign), ref[i][mi, l])
                    ok = True
                elif s:
                    path = (
                        nets[s]
                        .rollout(*history(h, 3), command(c))["P"][0]
                        .numpy()
                        .astype(float)
                    )
                    ok = len(path) == 10
                else:
                    path, ok = nets[s].rollout((h[:, :5], h[:5, 5:]), 3, c)
                witness, issue = check(lib, h, c, path, fit["bounds"], ok)
                if k in REUSE:
                    assert issue == (-1, "ok")
                    if l >= 4:
                        for j, ids in enumerate(rec.donors, 6):
                            assert (witness[j - 1] == ids).all(1).any()
                paths.append(path)
                rows.append(
                    dict(
                        origin=i,
                        day=d,
                        idx=r.idx,
                        fid=r.fid,
                        sign=r.sign,
                        seed=s,
                        leaf=k,
                        path=path,
                        witness=witness,
                        sets=sets,
                        triple=triple,
                        step=issue[0],
                        reason=issue[1],
                    )
                )
            for j, width in [(3, 9), (6, 3)]:
                for k, path in enumerate(paths):
                    np.testing.assert_allclose(
                        path[:j], paths[k // width * width][:j], atol=1e-5, rtol=1e-5
                    )
    return pd.DataFrame(rows)


def main():
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    df, t, x, old = frozen()
    _, _, p, _, _, _, idx, z = dataset()
    same(idx, np.arange(147))
    sub = x.loc[p["origin"]]
    assert sub.S.all() and (sub["mode"] == 3).all()
    ref = dict(zip(sub.index, z.transpose(1, 0, 2, 3, 4)))
    frames = []
    for d, g in sub.groupby("day"):
        dest = LOCAL / f"paths{d}.pkl"
        if not dest.exists():
            data = replay(d, g, df, t, old, ref)
            data.to_pickle(dest.with_suffix(".tmp"))
            dest.with_suffix(".tmp").replace(dest)
        data = pd.read_pickle(dest)
        same(data.origin, np.repeat(g.index, 108))
        same(data.seed, np.tile(np.repeat([0, 17, 29, 43], 27), len(g)))
        same(data.leaf, np.tile(np.arange(27), len(g) * 4))
        for key in ["day", "idx", "fid", "sign"]:
            same(data[key], g.loc[data.origin, key])
        frames.append(data)
        print(d, len(data), data.reason.value_counts().to_dict(), flush=True)
    a = pd.concat(frames, ignore_index=True)
    a["start_fail"] = a.triple.isna()
    a["loss"] = np.where(
        a.start_fail,
        "start",
        np.where(a.reason == "ok", "ok", a.reason + "_" + a.step.astype(str)),
    )
    keep = a.loss.eq("ok").groupby(a.origin).all().loc[sub.index]
    lock(
        "support",
        origin=sub.index,
        idx=sub.idx,
        day=sub.day,
        fid=sub.fid,
        sign=sub.sign,
        keep=keep,
    )
    counts = pd.crosstab([a.day, a.leaf], a.loss)
    counts["lost_origins"] = (
        a[a.loss != "ok"]
        .groupby(["day", "leaf"])
        .origin.nunique()
        .reindex(counts.index, fill_value=0)
    )
    counts.to_csv(OUT / "losses.csv")
    cover = []
    for d, g in sub.groupby("day"):
        q = g.loc[keep.loc[g.index]]
        b = a[a.day == d]
        cover.append(
            dict(
                day=d,
                original=len(g),
                start_fail=b[b.start_fail].origin.nunique(),
                path_fail_after_start=b[
                    (~b.start_fail) & (b.reason != "ok")
                ].origin.nunique(),
                starts=len(q),
                flights=q.fid.nunique(),
            )
        )
    print(cover)
    pd.DataFrame(cover).to_csv(OUT / "coverage.csv", index=False)


if __name__ == "__main__":
    main()
