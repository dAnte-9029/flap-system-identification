"""Freeze support, blocks and signed templates before constructing residuals."""
import csv
from itertools import combinations
from e24_train import ROOT, DEST, DAYS, SEEDS, load, complete
from e24_replay import simulator, history, command
from e21_models import Model, valid
from e21_support import Library, LIMIT, plans, point
import numpy as np
import pandas as pd
import torch

LOCAL = ROOT.with_name("fwav00-e25")
OUT = DEST.with_name("diagnostics_e25")
MODELS = [("N", 0)] + [("P", s) for s in SEEDS]
L = [1, 0.5, 0, 0.5, 1, 0.5, 0, 0, 0, 0]


def close(a, b, tol=1e-9):
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol, equal_nan=False)


def frozen():
    df, t, ev = load("data")
    x = pd.read_pickle(ROOT / "events.pkl")[
        ["day", "fid", "idx", "mode", "sign", "S"]
    ].copy()
    mid = ev[ev.mid]
    assert (
        len(x) == 414
        and x.index.is_unique
        and x.idx.is_unique
        and 26 not in set(df.fid)
    )
    np.testing.assert_array_equal(x.index, mid.index)
    for k in ["day", "fid", "mode", "idx", "sign"]:
        np.testing.assert_array_equal(x[k], mid[k])
    for k in ["day", "fid", "mode", "block", "k"]:
        np.testing.assert_array_equal(df.loc[x.idx, k], mid[k])
    np.testing.assert_array_equal(x.S, load("support").loc[x.index, "S"])
    np.testing.assert_array_equal(x.sign, np.sign(t[x.idx, 5, 5]))
    np.testing.assert_array_equal(np.load(ROOT / "truth.npy"), t[x.idx, 6:, :5])
    x["us"] = ev.loc[x.index, "us"]
    assert x[x.S]["mode"].value_counts().to_dict() == {3: 147, 15: 10}
    paths = {}
    with (DEST / "jobs.csv").open() as f:
        jobs = {(int(r["day"]), int(r["seed"])): r for r in csv.DictReader(f)}
    for d in DAYS:
        fit = load(f"fit{d}")
        np.testing.assert_array_equal(fit["train"], df.index[df.day != d])
        assert set(df.loc[fit["train"], "day"]) == set(DAYS + [14]) - {d}
        for s in SEEDS:
            info = complete(d, s)
            assert jobs[d, s] == {k: str(v) for k, v in info.items()} and info[
                "windows"
            ] == len(fit["train"])
        for r in pd.read_pickle(ROOT / f"paths{d}.pkl").itertuples():
            key = (r.origin, r.kind, r.seed)
            assert r.day == d == x.at[r.origin, "day"] and key not in paths
            paths[key] = r
    return df, t, x, paths


def reproduce(x, paths):
    sub = x[x.S]
    tab = pd.read_csv(DEST / "response.csv").set_index(
        ["model", "seed", "pair", "day", "step"], verify_integrity=True
    )
    errors = []
    for m, s in MODELS + [("G", 0)] + [("D", s) for s in SEEDS]:
        for pair in ["BA", "HB"]:
            a, b = [
                np.stack([paths[i, m + k, s].path for i in sub.index]) for k in pair
            ]
            diff = np.degrees(a - b) * sub.sign.to_numpy()[:, None, None]
            z = np.stack([diff[:, :, 0], diff[:, :, 4], diff[:, :, 4] < 0], -1)
            daily = [z[sub.day == d].mean(0) for d in DAYS]
            for d, v in zip(DAYS + [0], daily + [np.mean(daily, 0)]):
                ref = np.array(
                    [
                        tab.loc[(m, s, pair, d, j), ["roll", "yaw", "negative"]].values
                        for j in range(1, 11)
                    ],
                    float,
                )
                close(v, ref)
                errors.append(abs(v - ref).max())
    assert len(errors) * 10 == len(tab) == 1280
    return max(errors)


@torch.inference_mode()
def generate(df, t, x, paths):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for d, g in x.groupby("day"):
        fit = load(f"fit{d}")
        lib = Library(df.loc[fit["train"]], t)
        n = Model(fit, "N")
        nets = {s: simulator(d, s, fit) for s in SEEDS}
        for net in nets.values():
            del net.heads["D"]
        for i, r in g.iterrows():
            prefix = t[r.idx, :6]
            u = np.tile(prefix[5, 5:], (10, 1))
            u[:, 0] *= L
            a, b = plans(prefix)
            np.testing.assert_array_equal(a[:3], u[:3])
            np.testing.assert_array_equal(u[0], b[0])
            close(u[:, 0].sum() * 0.2, 0.7 * prefix[5, 5])
            close(u[:, 0].sum(), b[:, 0].sum())
            close((u - a)[2:], (b - a)[:-2])
            for m, s in MODELS:
                if m == "N":
                    p, _ = n.rollout((prefix[:, :5], prefix[:5, 5:]), 3, u)
                else:
                    p = (
                        nets[s]
                        .rollout(*history(prefix, 3), command(u))["P"][0]
                        .numpy()
                        .astype(float)
                    )
                original = paths[i, m + "A", s]
                close(p[:3], original.path[:3], 1e-5)
                for k in "BH":
                    close(p[0], paths[i, m + k, s].path[0], 1e-5)
                assert original.hits[0]
                hits = np.zeros(10, bool)
                hits[0] = original.hits[0]
                states = np.vstack([prefix[4:6, :5], p])
                for j in range(1, 10):
                    if j + 1 >= len(states) or not valid(states[j + 1]):
                        break
                    q = point(states[j + 1], states[j - 1], u[j], u[j - 1])
                    hits[j] = len(lib.find(3, False, q)) > 0
                np.testing.assert_array_equal(hits[:3], original.hits[:3])
                lo, hi = fit["bounds"]
                rows.append(
                    dict(
                        origin=i,
                        kind=m + "L",
                        seed=s,
                        path=p,
                        hits=hits,
                        fail=len(p) != 10 or not all(map(valid, p)),
                        outside=((p[:, :4] < lo) | (p[:, :4] > hi)).any(),
                    )
                )
    assert len(rows) == 588
    pd.DataFrame(rows).to_pickle(LOCAL / "L.pkl")


def eligibility(x, paths):
    stats = []

    def ok(r):
        return not r.fail and not r.outside and all(r.hits)

    for k in "ABHL":
        x[k] = True
        for m, s in MODELS:
            rs = [paths[i, m + k, s] for i in x.index]
            x[k] &= np.array([ok(r) for r in rs])
            hits = np.stack([r.hits for r in rs])
            stats.append(
                dict(
                    plan=k,
                    model=m,
                    seed=s,
                    n=len(rs),
                    fail=sum(r.fail for r in rs),
                    outside=sum(r.outside for r in rs),
                    unsupported=sum(~hits.all(1)),
                    **{f"miss{j}": sum(~hits[:, j]) for j in range(10)},
                )
            )
    pd.DataFrame(stats).to_csv(OUT / "support.csv", index=False)
    x["G"] = [all(ok(paths[i, "G" + k, 0]) for k in "AB") for i in x.index]
    return x


def match(x, t):
    a = t[x.idx, :6]
    z = point(a[:, 5, :5], a[:, 3, :5], a[:, 5, 5:], a[:, 4, 5:])
    byid = dict(zip(x.index, z))
    pool = x[x.A & x.B]
    candidates = []
    daily = []
    for d in DAYS:
        g = x[x.day == d]
        q = pool[pool.day == d]
        counts = np.zeros(4, int)
        for fid, f in q.groupby("fid"):
            choices = []
            stages = [False] * 4
            for i, k in combinations(sorted(f.index), 2):
                stages[0] = True
                if f.at[i, "sign"] != f.at[k, "sign"]:
                    continue
                stages[1] = True
                if abs(int(f.at[i, "us"]) - int(f.at[k, "us"])) < 3200000:
                    continue
                stages[2] = True
                gap = abs(byid[i] - byid[k]) / LIMIT
                if gap[6] > 1:
                    continue
                stages[3] = True
                choices.append((np.linalg.norm(gap), i, k, gap))
            counts += stages
            if choices:
                distance, i, k, gap = min(choices, key=lambda c: c[:3])
                candidates.append(
                    dict(
                        day=d,
                        fid=fid,
                        i=i,
                        k=k,
                        distance=distance,
                        gap=gap,
                        sign=int(f.at[i, "sign"]),
                        common=bool(f.loc[[i, k], ["H", "L"]].all().all()),
                        ng=bool(f.loc[[i, k], "G"].all()),
                    )
                )
        daily.append(
            dict(
                day=d,
                events=len(g),
                flights=g.fid.nunique(),
                **{"miss_" + k: int((~g[k]).sum()) for k in "ABHL"},
                BA=len(q),
                HB=sum(g.H & g.B),
                LB=sum(g.L & g.B),
                supported_flights=q.fid.nunique(),
                two=counts[0],
                same_sign=counts[1],
                separated=counts[2],
                eligible=counts[3],
            )
        )
    pairs = pd.DataFrame(
        candidates,
        columns=["day", "fid", "i", "k", "distance", "gap", "sign", "common", "ng"],
    ).sort_values(["day", "distance", "fid", "i", "k"])
    pairs["round"] = pairs.groupby("day").cumcount()
    selected = pairs.sort_values(["round", "day"]).head(12).reset_index(drop=True)
    for row in daily:
        s = selected[selected.day == row["day"]]
        row.update(
            selected=len(s),
            positive=sum(s.sign == 1),
            negative=sum(s.sign == -1),
            common=s.common.sum(),
            ng=s.ng.sum(),
        )
    pd.DataFrame(daily).to_csv(OUT / "flow.csv", index=False)
    if len(selected):
        gaps = np.stack(selected.gap)
        values = np.column_stack([selected.distance, gaps])
        pd.DataFrame(
            dict(
                metric="distance roll pitch tas climb droll dyaw b e h prev_b prev_e prev_h".split(),
                minimum=values.min(0),
                median=np.median(values, 0),
                mean=values.mean(0),
                maximum=values.max(0),
            )
        ).to_csv(OUT / "balance.csv", index=False)
    return selected


def template(x, paths, ids, pair, held):
    def y(m, s, k):
        return np.stack(
            [
                np.degrees(paths[i, m + k, s].path[:, 4].astype(float))
                * x.at[i, "sign"]
                for i in ids
            ]
        )

    n, p = [], []
    for k in pair:
        n.append(y("N", 0, k))
        p.append(
            np.mean([y("P", s, k) for s in SEEDS if s != held], 0)
            if held
            else y("G", 0, k)
        )
    return dict(
        ids=ids,
        c=(n[0] + n[1] + p[0] + p[1]) / 4,
        dn=n[0] - n[1],
        dp=p[0] - p[1],
        other=y("P", held, pair[0]) - y("P", held, pair[1]) if held else p[0] - p[1],
    )


def main():
    OUT.mkdir(exist_ok=True)
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    df, t, x, paths = frozen()
    err = reproduce(x, paths)
    print("E24 max error", err, flush=True)
    x = x[x.S & (x["mode"] == 3)].copy()
    if not (LOCAL / "L.pkl").exists():
        generate(df, t, x, paths)
    new = pd.read_pickle(LOCAL / "L.pkl")
    paths.update({(r.origin, r.kind, r.seed): r for r in new.itertuples()})
    eligibility(x, paths)
    pairs = match(x, t)
    x.to_pickle(LOCAL / "pool.pkl")
    pairs.to_pickle(LOCAL / "blocks.pkl")
    jobs = []
    for group, subset, comparisons, seeds in [
        ("main", pairs, ["BA"], SEEDS),
        ("common", pairs[pairs.common.astype(bool)], ["BA", "HB", "LB"], SEEDS),
        ("reference", pairs[pairs.ng.astype(bool)], ["BA"], [0]),
        (
            "matched",
            pairs[pairs.ng.astype(bool)],
            ["BA"],
            SEEDS if not pairs.ng.all() else [],
        ),
    ]:
        if not len(subset):
            continue
        ids = subset[["i", "k"]].to_numpy().flatten()
        for pair in comparisons:
            for held in seeds:
                name = f"{group}_{pair}_{held}"
                np.savez(LOCAL / (name + ".npz"), **template(x, paths, ids, pair, held))
                jobs.append(
                    dict(
                        group=group,
                        pair=pair,
                        held=held,
                        blocks=len(subset),
                        days=subset.day.nunique(),
                        name=name,
                    )
                )
    pd.to_pickle(jobs, LOCAL / "templates.pkl")
    print(pd.read_csv(OUT / "flow.csv").to_string(index=False))
    print("selected", len(pairs), "common", pairs.common.sum(), "NG", pairs.ng.sum())


if __name__ == "__main__":
    main()
