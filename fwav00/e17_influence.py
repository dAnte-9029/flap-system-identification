"""E17. Refit on whole-flight deletions and project M2 onto fixed mode slopes."""
import hashlib
import json
import platform
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import scipy

import e16_effectiveness as e

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "diagnostics_e17"
BASE = "f7d78c185c146223676db9d635a1f264ab4ae147"
PLAN = "17653e0865b7bdc446e5d38ad5dadd7b3d997016"
DAYS = (6, 11, 12, 13, 15, 16, 18)
GROUPS = ("F", "D26", "D23", "D24", "D25")
SIDES = ("left", "right")
KEYS = ["row", "day", "flight", "mode", "fw", "t"]
EPS = 1e-12


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT.parent).decode().strip()


def inputs():
    files = ["config.json", "flights.csv", "origins.parquet", "members.parquet", "oof.parquet"]
    blobs, recovered = {}, []
    with TemporaryDirectory(prefix="fwav-e17-") as temp:
        paths = {}
        for name in files:
            path = e.OUT / name
            obj = git("rev-parse", f"{BASE}:fwav00/diagnostics_e16/{name}")
            if not path.is_file() or git("hash-object", "--no-filters", str(path)) != obj:
                path = Path(temp) / name
                path.write_bytes(subprocess.check_output(["git", "cat-file", "blob", obj], cwd=ROOT))
                assert git("hash-object", "--no-filters", str(path)) == obj
                recovered.append(name)
            paths[name], blobs[name] = path, obj
        cfg = json.loads(paths["config.json"].read_text())
        flights = pd.read_csv(paths["flights.csv"]).set_index("flight", verify_integrity=True)
        g = pd.read_parquet(paths["origins.parquet"])
        links = pd.read_parquet(paths["members.parquet"])
        ref = pd.read_parquet(paths["oof.parquet"])

    assert cfg["source"] == "trajectory_v3_september_expanded train"
    assert cfg["Z"] == e.Z and cfg["W"] == e.W and cfg["query"] == e.QUERY
    assert cfg["interactions"]["M2"] == e.TERMS["M2"]
    assert sorted(g.day.unique()) == cfg["days"] == sorted((*DAYS, 14))
    assert set(g["mode"]) == {3, 15} and len(flights) == 41
    assert len(g) == 41365 and g.flight.nunique() == 40 and (g.row == np.arange(len(g))).all()
    for col in ["day", "fw"]:
        np.testing.assert_array_equal(g[col], flights.loc[g.flight, col])
    logs = flights.loc[flights.day == 14, "log_id"]
    assert logs.index.tolist() == [23, 24, 25, 26]
    assert [Path(v).name.split("_")[1] for v in logs] == ["11", "12", "13", "14"]
    assert Path(logs[26]).name == "log_14_2026-9-14-18-34-22.ulg"
    assert flights.loc[logs.index, "firmware"].nunique() == 1
    np.testing.assert_array_equal(g.U, g.D_now - g.D)
    np.testing.assert_array_equal(g.Y, g.p_end - g.p)
    assert ((g.pre < g.t) & (g.t < g.post) & (g.post <= g.t + 100000)).all()
    pd.testing.assert_frame_equal(e.membership(g), links)
    common = g.loc[links.common]
    assert len(common) == 37366 and common.flight.nunique() == 40
    assert (common.flight == 26).sum() == 896
    test = common[common.day != 14]
    assert len(test) == 33072 and test.flight.nunique() == 36
    pd.testing.assert_frame_equal(common[KEYS + ["Y"]].reset_index(drop=True), ref[KEYS + ["Y"]])
    info = dict(baseline=BASE, plan=PLAN, source=cfg["source"], input_blobs=blobs,
                restored_in_temp=recovered, deleted_log_ids=logs.to_dict(),
                grid_by_flight=g.groupby("flight").size().to_dict(),
                common_by_flight=common.groupby("flight").size().to_dict())
    return g, links, ref, info


def ids(values):
    return ",".join(map(str, sorted(set(values))))


def select(g, links, day, group):
    # Drop complete flights on the full grid. Never use original row as a local offset.
    if group in SIDES:
        others = [d for d in DAYS if d != day]
        days = others[SIDES.index(group)::2]
        keep = g.day.isin(days + [day])
    else:
        days = sorted(set(e.DAYS) - {day})
        keep = g.flight != (-1 if group == "F" else int(group[1:]))
    grid = g.loc[keep].reset_index(drop=True)
    original = grid.row.to_numpy()
    local = e.membership(grid.assign(row=np.arange(len(grid))))
    old = links.iloc[original].reset_index(drop=True)
    np.testing.assert_array_equal(local.common, old.common)
    for h, (left, right) in e.WINDOWS.items():
        # Compare both bounds including on incomplete histories. Deletion preserves
        # contiguity inside each flight, so the offset applies to both endpoints.
        for col in ("lo_", "hi_"):
            np.testing.assert_array_equal(local[col+h] + original - local.row, old[col+h])
        valid = local.common
        lo = local.loc[valid, "lo_"+h].to_numpy()
        last = local.loc[valid, "hi_"+h].to_numpy() - 1
        for key in ("day", "flight", "segment", "block", "sub", "mode"):
            a = grid[key].to_numpy()
            assert ((a[lo] == a[valid]) & (a[last] == a[valid])).all()
        t = grid.t.to_numpy()
        assert ((t[lo] >= t[valid]-left) & (t[last] < t[valid]-right)).all()
        assert (grid.post.to_numpy()[last] < grid.earliest_pub.to_numpy()[valid]).all()
    return days, grid, local[local.common]


def nested(grid, days, day, group, tables):
    # No parameter cache, including between inner folds or the perturbation check.
    result = np.full((len(grid), 2), np.nan)
    params = []
    for held in [day, *days]:
        train_days = set(days) - {held}
        tr = grid[grid.day.isin(train_days)]
        te = grid[grid.day == held]
        assert set(tr.day) == train_days and not ({held, day} & train_days)
        assert not set(te.flight) & set(tr.flight)
        assert len(train_days) == (3 if group in SIDES else 7) - int(held != day)
        coef = e.first(tr, ["U", "Y"], defaultdict(list))
        params.append(coef)
        result[te.index] = np.column_stack((e.modes(te), te[e.Z].to_numpy(float))) @ coef
        tables["folds"].append(dict(day=day, group=group, held=held, train_days=ids(tr.day),
                                    train_flights=ids(tr.flight), grid=len(tr), held_grid=len(te),
                                    held_flights=ids(te.flight)))
    assert np.isfinite(result).all()
    return result, np.stack(params)


def project(tr, a2, b2, day, group, tables):
    weights = e.equal_weight(tr)
    v = tr.v.to_numpy()
    target = tr.Y.to_numpy() - a2
    fixed = {}
    for mode in (3, 15):
        same = tr["mode"].to_numpy() == mode
        denom = weights[same] @ (v[same]**2)
        if denom <= 0:
            raise ValueError(f"Unidentified projection {day} {group} {mode}")
        c = weights[same] @ (v[same]*target[same]) / denom
        dual = weights[same] @ (v[same]**2*b2[same]) / denom
        fixed[mode] = c
        tables["projection"].append(dict(day=day, group=group, mode=mode, denominator=denom,
                                         c=c, c_from_slope=dual, rows=same.sum()))
    # Unweighted sufficient statistics by flight and mode for an independent reduction.
    moments = tr[["day", "flight", "mode"]].rename(columns={"day": "train_day"}).copy()
    moments["v2"], moments["vy"], moments["v2b"] = v*v, v*target, v*v*b2
    by = moments.groupby(["train_day", "flight", "mode"])
    stats = by[["v2", "vy", "v2b"]].sum().assign(n=by.size()).reset_index()
    tables["moments"].extend(stats.assign(day=day, group=group).to_dict("records"))
    return fixed


def fit(g, links, day, group, tables):
    days, grid, use = select(g, links, day, group)
    first, params = nested(grid, days, day, group, tables)
    grid["qU"], grid["mY"] = first.T
    grid["v"], grid["w"] = grid.U - grid.qU, grid.Y - grid.mY
    history = e.history(grid.v.to_numpy(), grid.w.to_numpy(), use)
    common = grid.loc[use.index].join(history)
    tr, te = common[common.day != day], common[common.day == day]
    assert set(tr.day) == set(days) and set(tr.flight) == set(grid.loc[grid.day != day, "flight"])
    assert not set(tr.flight) & set(te.flight)
    small = group in SIDES
    models = ["M2"] if small else ["M1", "M2"]
    detail = defaultdict(list)
    pred = e.second(tr, te, day, models, group, detail)
    tables["rank"].extend(detail["rank"])
    coef = pd.DataFrame(detail["coefficients"])
    tables["slopes"].extend(coef[coef.term.str.startswith("v:") | (coef.term == "v")].to_dict("records"))
    m2 = coef[coef.model == "M2"].set_index("term").raw
    # Recover the unstandardized slope, without referring to any held-out response.
    def slope(df):
        return (m2["v"] + (df["mode"].to_numpy() == 15)*m2["v:mode15"]
                + df[e.K].to_numpy() @ m2[["v:"+k for k in e.K]].to_numpy())

    np.testing.assert_allclose(slope(te), pred.slope_M2, atol=1e-9, rtol=0)
    if not small:
        additive = np.column_stack((e.modes(tr), tr[e.Z+e.B+e.G].to_numpy()))
        a2 = tr.mY.to_numpy() + additive @ m2[e.W].to_numpy()
        fixed = project(tr, a2, slope(tr), day, group, tables)
        pred["c"] = te["mode"].map(fixed)
        pred["a2"] = pred.M2 - pred.v*pred.slope_M2
        pred["M2fix"] = pred.a2 + pred.v*pred.c
        pred["P"] = pred.a2 + pred.v*pred.slope_M1
    if group in ("F", "D26", *SIDES):
        pred["S"] = e.support(tr, te, day, detail).S
    return pred.set_index("row"), (params, coef)


def reproduce(pred, ref, checks):
    target = ref[ref.day == pred.day.iloc[0]].set_index("row")
    pd.testing.assert_frame_equal(pred[KEYS[1:]+["S"]], target[KEYS[1:]+["S"]])
    cols = ["v", "mY", "M1", "M2", "slope_M1", "slope_M2"]
    errors = (pred[cols] - target[cols]).abs()
    assert np.isfinite(errors).all().all() and errors.max().max() <= 1e-9
    checks.append(dict(day=pred.day.iloc[0], rows=len(pred), identity=True, support=True,
                       **errors.max().to_dict()))


def isolate(g, links, day, pred, params):
    changed = g.copy()
    mask = changed.flight == 26
    changed.loc[mask, ["U", "Y"]] += [1., 10.]
    other, (stage1, stage2) = fit(changed, links, day, "D26", defaultdict(list))
    np.testing.assert_array_equal(stage1, params[0])
    pd.testing.assert_frame_equal(stage2, params[1], check_exact=True)
    pd.testing.assert_frame_equal(other, pred, check_exact=True)
    return dict(day=day, modified_rows=int(mask.sum()), delta_U=1., delta_Y=10.,
                first_exact=True, second_exact=True, predictions_and_S26_exact=True)


def run(g, links, ref, info, tables):
    outputs = []
    for d in DAYS:
        out = g.loc[links.common & (g.day == d), KEYS + ["block", "segment", "start", "Y"]].set_index("row")
        out["bin"] = (out.t - out.start) // 1000000
        for group in (*GROUPS, *SIDES):
            pred, params = fit(g, links, d, group, tables)
            pd.testing.assert_frame_equal(pred[KEYS[1:]], out[KEYS[1:]])
            if group == "F":
                reproduce(pred, ref, tables["reproduction"])
            if group == "D26":
                out["S26"] = pred.S
                if d == DAYS[0]:
                    info["isolation"] = isolate(g, links, d, pred, params)
            if group in SIDES:
                out[group], out["S_"+group] = .02*pred.slope_M2, pred.S
            else:
                cols = ["M1", "P", "M2fix", "M2"]
                if group == "D26":
                    cols += ["slope_M2", "c"]
                out = out.join(pred[cols].add_prefix(group+"_"))
        out["joint"] = out.S26 & out.S_left & out.S_right
        outputs.append(out)
        print(f"day {d}: F replicated, common {len(out)}, S26 {out.S26.sum()}, joint {out.joint.sum()}", flush=True)
    return pd.concat(outputs).reset_index()


def direction(series, eligible):
    x = series.reindex(DAYS).to_numpy(float)
    valid = np.isfinite(x)
    ok = eligible and valid.all()
    high, low = np.nanargmax(x), np.nanargmin(x)
    pos, neg = (x > EPS).sum(), (x < -EPS).sum()
    upper = np.nanmean(np.delete(x, high))
    lower = np.nanmean(np.delete(x, low))
    mean = np.nanmean(x)
    positive = ok and pos >= 6 and mean > EPS and upper > EPS
    negative = ok and neg >= 6 and mean < -EPS and lower < -EPS
    return dict(mean=mean, positive=pos, tied=valid.sum()-pos-neg, negative=neg,
                best=DAYS[high], without_max=upper, worst=DAYS[low], without_min=lower,
                eligible=ok, direction=1 if positive else -1 if negative else 0)


def alignment(sub, day, tables):
    wt = e.equal_weight(sub)
    x = sub[["left", "right"]].to_numpy()
    centered = x.copy()
    for mode in sub["mode"].unique():
        ix = sub["mode"].to_numpy() == mode
        centered[ix] -= np.average(x[ix], weights=wt[ix], axis=0)
    u, z = centered.T
    align = pd.Series(wt*u*z).groupby(sub.flight.to_numpy()).sum()
    for flight, value in align.items():
        tables["alignment"].append(dict(day=day, flight=flight, product=value))
    denom = wt @ (u*u + z*z)
    return dict(day=day, J=2*align.sum()/denom if denom else np.nan,
                rms_left=np.sqrt(wt @ (u*u)), rms_right=np.sqrt(wt @ (z*z)),
                rms_difference=np.sqrt(wt @ (x[:, 0]-x[:, 1])**2),
                positive=(align > EPS).sum(), tied=(abs(align) <= EPS).sum(),
                negative=(align < -EPS).sum())


def quartiles(df):
    values = .02*(df.D26_slope_M2 - df.D26_c).to_numpy()
    idx = values.argsort()
    cdf = np.cumsum(e.equal_weight(df)[idx])
    return dict(zip(("q25", "median", "q75"), values[idx[cdf.searchsorted([.25, .5, .75])]]))


def evaluate(out, tables):
    ranks = pd.DataFrame(tables["rank"])
    valid = ((ranks["rank"] == ranks["columns"]) & ranks.identified).groupby(ranks.kind).all()
    for d, sub in out.groupby("day"):
        for key in ("all", "S26", "S_left", "S_right", "joint"):
            s = sub if key == "all" else sub[sub[key]]
            bins = len(s.drop_duplicates(["flight", "block", "bin"]))
            tables["coverage"].append(dict(day=d, sample=key, n=len(s), excluded=len(sub)-len(s),
                                           fraction=len(s)/len(sub), flights=s.flight.nunique(), bins=bins,
                                           S26_outside=(~sub[key] & sub.S26).sum() if key != "all" else 0))
        tables["repeat"].append(alignment(sub[sub.joint], d, tables))
    coverage = pd.DataFrame(tables["coverage"])
    def covered(key):
        c = coverage[coverage["sample"] == key]
        return (c.n > 0).all() and ((c.flights >= 2) & (c.bins >= 20)).sum() >= 6

    j = pd.DataFrame(tables["repeat"]).set_index("day").J
    tables["summary"].append(dict(sample="joint", group="left_right", metric="J",
                                  **direction(j, covered("joint") and valid[list(SIDES)].all())))
    for sample, data in [("S26", out[out.S26]), ("all", out)]:
        tables["contrast"].append(dict(sample=sample, day="pooled", **quartiles(data)))
        rows, effects = [], []
        for d, sub in data.groupby("day"):
            wt = e.equal_weight(sub)
            tables["contrast"].append(dict(sample=sample, day=d, **quartiles(sub)))
            losses = {}
            for group in GROUPS:
                a, b, c, m = [wt @ (sub.Y - sub[group+"_"+model]).to_numpy()**2
                              for model in ("M1", "P", "M2fix", "M2")]
                losses[group] = dict(M1=a, P=b, M2fix=c, M2=m, A=a-b, B=b-c, H=c-m, T=a-m)
                rows.append(dict(sample=sample, day=d, group=group, **losses[group]))
            ref = losses["F"]
            recovery = {}
            for group in GROUPS[1:]:
                recovery[group] = np.array([ref[k]-losses[group][k] for k in ("M1", "M2", "T")])
            controls = np.mean([recovery[g] for g in GROUPS[2:]], axis=0)
            recovery.update(controls=controls, excess=recovery["D26"]-controls)
            for group, (r1, r2, diff) in recovery.items():
                effects.append(dict(sample=sample, day=d, group=group, R1=r1, R2=r2, C=diff))
        tables["daily"].extend(rows)
        tables["influence"].extend(effects)
        for group, sub in pd.DataFrame(rows).groupby("group"):
            s = sub.set_index("day")
            rms = np.sqrt(s[["M1", "P", "M2fix", "M2"]].mean())
            tables["rmse"].append(dict(sample=sample, group=group, **rms, fix_minus_M2=rms.M2fix-rms.M2))
            for metric in ("H", "T", "A", "B"):
                tables["summary"].append(dict(sample=sample, group=group, metric=metric,
                    **direction(s[metric], covered(sample) and valid[group])))
        for group, sub in pd.DataFrame(effects).groupby("group"):
            relevant = GROUPS[2:] if group == "controls" else GROUPS if group == "excess" else [group]
            for metric in ("R1", "R2", "C"):
                tables["summary"].append(dict(sample=sample, group=group, metric=metric,
                    **direction(sub.set_index("day")[metric], covered(sample) and valid["F"] and valid[list(relevant)].all())))

    slopes = pd.DataFrame(tables["slopes"])
    b1 = slopes[slopes.model == "M1"].pivot(index=["day", "kind"], columns="term", values="raw")
    modes = pd.DataFrame(tables["projection"])
    modes["b1"] = [b1.loc[d, g]["v"] + (m == 15)*b1.loc[d, g]["v:mode15"]
                   for d, g, m in modes[["day", "group", "mode"]].values]
    for name in ("b1", "c"):
        base = modes[modes.group == "F"].set_index(["day", "mode"])[name]
        modes[name+"_minus_F"] = modes[name] - base.reindex(pd.MultiIndex.from_frame(modes[["day", "mode"]])).to_numpy()
    tables["projection"] = modes


def main():
    g, links, ref, info = inputs()
    tables = defaultdict(list)
    out = run(g, links, ref, info, tables)
    evaluate(out, tables)
    info.update(days=DAYS, groups=GROUPS, independent=SIDES, modes=[3, 15],
                first="uncached ridge 0.01 on retained full grid, nested leave-day-out",
                second="E16 weighted least squares M1/M2, independent sides M2 only",
                K=e.K, ridge=.01, shrink=.01, span=.02, support="E16 section 6.1, D26",
                tolerance=EPS, min_days=6, min_bins=20, min_flights=2,
                quantile="inverse weighted empirical CDF", weights="equal day / flight / origin",
                command="OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/fwav00-mpl "
                        "/home/zn/anaconda3/envs/flap-train-gpu/bin/python fwav00/e17_influence.py",
                python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    OUT.mkdir(exist_ok=True)
    out.to_parquet(OUT/"predictions.parquet", index=False, compression="zstd")
    for name, data in tables.items():
        pd.DataFrame(data).to_csv(OUT/(name+".csv"), index=False)
    (OUT/"config.json").write_text(json.dumps(info, indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
