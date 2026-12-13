"""E7: cost of ranking recorded short maneuvers on held-out flight dates."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from diagnose import prefix
from e45_common import FONT, dataset
from study import (ALT, BANK, E, FWD, HISTORY, N, P, R, RAD, RIGHT, TH, V, W, YAW,
                   fit, forward, run, truth)

HERE = Path(__file__).resolve().parent
OUT = HERE / "diagnostics_e7"
SCENES = {"entry": ("转入", "M0", 1, "°"), "exit": ("退出", "M0", 1, "°"),
          "comp": ("补偿", "M1", 2, "m")}
TIMES = (.5, 1, 2)
FUTURE = 10
GAP = 3_200_000
TOL = 1e-9
STATE = ["roll_deg", "pitch_deg", "tas_mps", "climb_mps", "forward_mps", "right_mps",
         "roll_change_deg", "yaw_change_deg"]
CHANNELS = ["bank_deg", "pitch_deg", "thrust"]
LIMIT = np.array([8, 5, 1, .6, 1.8, 1.5, 8, 5, 8, 3, .07])


def save(df, name):
    df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")


def enumerate_origins(blocks):
    """Expose only origin state, two past states and six reference rows to matching."""
    meta, states, commands, audit = [], [], [], []
    for n, block in enumerate(blocks):
        x = block.x
        k = np.flatnonzero(forward(x))
        before, after = k < HISTORY, k + FUTURE >= len(x)
        valid = ~(before | after)
        audit.append(dict(date=block.date, grid=len(x), forward=len(k),
                          short_history=before.sum(), short_future=after.sum(),
                          both=(before & after).sum(), incomplete=(~valid).sum(), kept=valid.sum()))
        k = k[valid]
        if not len(k):
            continue
        meta.extend((block.date, block.flight, block.mode, block.t[j], n, j) for j in k)
        # prepare already unwraps absolute heading within the continuous block.
        state = x[k][:, [R, P, V, W, FWD, RIGHT]]
        delta = (x[k][:, [R, YAW]] - x[k-2][:, [R, YAW]]) / RAD
        state[:, :2] /= RAD
        states.append(np.column_stack([state, delta]))
        commands.append(x[k[:, None] + np.arange(-3, 3), BANK:TH+1])
    df = pd.DataFrame(meta, columns=["date", "flight", "mode", "us", "block", "k"])
    assert not df.duplicated(["flight", "us"]).any()
    origins = pd.DataFrame(audit).groupby("date").sum()
    assert origins.kept.sum() == len(df)
    save(origins.reset_index(), "origins")
    u = np.concatenate(commands)
    u[:, :, :2] /= RAD
    return df, np.concatenate(states), u


def labels(scene, roll, old, new):
    b0, b1 = old[:, 0], new[:, 0]
    direction = np.sign(b0)
    turning = (abs(b0) >= 16) & (direction*roll >= 8)
    if scene == "entry":
        eligible = (abs(b0) <= 8) & (abs(roll) <= 8)
        return eligible, eligible & (abs(b1) >= 16), eligible & (abs(b1) <= 8), np.sign(b1)
    if scene == "exit":
        return turning, turning & (abs(b1) <= 8), turning & (direction*b1 >= 16), direction
    dp, df = (new-old)[:, 1:].T
    hold = turning & (direction*b1 >= 14)
    a = hold & (dp >= 1) & (df >= .03)
    b = hold & (abs(dp) <= .5) & (abs(df) <= .015)
    return turning, a, b, direction


def feasible_edges(scene, day, ids, df, states, u, old, new):
    """Filter the full within-day Cartesian product before greedy selection."""
    eligible, a, b, sign = labels(scene, states[:, 0], old, new)
    A, B = ids[a[ids]], ids[b[ids]]
    count = dict(scene=scene, date=day, total=len(ids), history=eligible[ids].sum(),
                 A=len(A), B=len(B), unclassified=(eligible & ~(a | b))[ids].sum(),
                 all_edges=len(A)*len(B))
    i, j = np.repeat(A, len(B)), np.tile(B, len(A))

    def keep(name, mask):
        nonlocal i, j
        i, j = i[mask], j[mask]
        count[name] = len(i)

    keep("same_mode", df["mode"].values[i] == df["mode"].values[j])
    keep("direction", np.ones(len(i), bool) if scene == "entry" else sign[i] == sign[j])
    change = new - old
    if scene == "comp":
        gap = change[i] - change[j]
        keep("action_gap", (gap[:, 1] >= 1) & (gap[:, 2] >= .03))
        other = [0]
    else:
        diff = sign[i]*(new[i, 0] - new[j, 0])
        keep("action_gap", diff >= 10 if scene == "entry" else -diff >= 10)
        other = [1, 2]

    # Each channel counts as one matching quantity, irrespective of time points.
    limits = np.r_[LIMIT, [7] if scene == "comp" else [3, .07]]
    names = STATE + ["old_" + c for c in CHANNELS] + ["action_" + CHANNELS[k] for k in other]
    diffs = np.column_stack([abs(states[i]-states[j]),
                             np.sqrt(np.mean((u[i, :3]-u[j, :3])**2, axis=1)),
                             np.sqrt(np.mean((u[i, 3:]-u[j, 3:])**2, axis=1))[:, other]])
    scaled = diffs / limits
    ok = np.ones(len(i), bool)
    for name, stop in [("state", 4), ("ground", 6), ("trend", 8), ("prior_refs", 11),
                       ("other_refs", len(limits))]:
        ok &= (scaled[:, :stop] <= 1).all(axis=1)
        count[name] = ok.sum()
    distance = np.sqrt(np.mean(scaled[ok]**2, axis=1))
    i, j = i[ok], j[ok]
    edges = pd.DataFrame(diffs[ok], columns=["diff_" + n for n in names])
    edges["distance"] = distance
    edges["sign"] = sign[i].astype(int)
    edges["mode"] = df["mode"].values[i]
    for side, idx in [("A", i), ("B", j)]:
        edges[side] = idx
        edges[side+"_flight"] = df.flight.values[idx]
        edges[side+"_us"] = df.us.values[idx]
        edges[side+"_bank_plus_deg"] = new[idx, 0]
        edges[side+"_dp_deg"] = change[idx, 1]
        edges[side+"_df"] = change[idx, 2]
    edges["bank_gap_deg"] = sign[i]*(new[i, 0]-new[j, 0])*(-1 if scene == "exit" else 1)
    edges["dp_gap_deg"] = change[i, 1]-change[j, 1]
    edges["df_gap"] = change[i, 2]-change[j, 2]
    valid = (edges.A_flight != edges.B_flight) | ((edges.A_us-edges.B_us).abs() >= GAP)
    count["within_pair_spacing"] = valid.sum()
    return count, edges[valid]


def freeze(blocks):
    df, states, u = enumerate_origins(blocks)
    old, new = u[:, :3].mean(axis=1), u[:, 3:].mean(axis=1)
    counts, pairs = [], []
    for scene in SCENES:
        for day, part in df.groupby("date"):
            count, edges = feasible_edges(scene, day, part.index.to_numpy(), df, states, u, old, new)
            order = ["distance", "A_flight", "A_us", "B_flight", "B_us"]
            used, selected = {}, []
            for row in edges.sort_values(order).itertuples():
                ends = [(row.A_flight, row.A_us), (row.B_flight, row.B_us)]
                if any(abs(t-s) < GAP for f, t in ends for s in used.get(f, [])):
                    continue
                for f, t in ends:
                    used.setdefault(f, []).append(t)
                selected.append(row.Index)
            chosen = edges.loc[selected]
            count.update(pairs=len(chosen), flights=len(used),
                         cross_flight=(chosen.A_flight != chosen.B_flight).sum())
            counts.append(count)
            if selected:
                pairs.append(chosen.assign(scene=scene, date=day))
    coverage = pd.DataFrame(counts)
    assert (coverage.history == coverage.A + coverage.B + coverage.unclassified).all()
    save(coverage, "coverage")
    print(coverage.to_string(index=False), flush=True)
    if not pairs:
        return df, pd.DataFrame()
    table = pd.concat(pairs, ignore_index=True)
    for _, sub in table.groupby("scene"):
        idx = sub[["A", "B"]].values.ravel()
        assert len(idx) == len(np.unique(idx))
        assert df.loc[idx].sort_values("us").groupby("flight").us.diff().dropna().ge(GAP).all()
    table.insert(0, "pair_id", np.arange(1, len(table)+1))
    first = ["pair_id", "scene", "date", "mode", "sign", "A", "B", "A_flight", "A_us", "B_flight", "B_us"]
    save(table[first + [c for c in table if c not in first]], "pairs")
    return df, table


def cost(delta, estimate):
    # A is the default, including predicted ties. Work in display units.
    choose_b = estimate < -TOL
    return np.where((abs(delta) > TOL) & (choose_b != (delta < 0)), abs(delta), 0.)


def verify_e1():
    e1 = pd.read_csv(HERE / "diagnostics/e1_pairs.csv")
    assert len(e1) == 73 and e1.date.nunique() == 8
    # A = low. For z = -drop, z_A - z_B = drop_high - drop_low.
    losses = [cost(e1.delta_real_m, pred) for pred in [0., e1.delta_M0_m, e1.delta_M1_m]]
    macro = pd.DataFrame(np.array(losses).T).groupby(e1.date).mean().mean()
    print("E1 rule, M0, M1", macro.values, flush=True)
    np.testing.assert_allclose(macro, [.147, .171, .167], atol=.00051, rtol=0)


def replay(model, tapes, scene):
    hist = tapes[:, :HISTORY+1].copy()
    hist[:, -1, BANK:TH+1] = hist[:, -2, BANK:TH+1]
    full = tapes[:, HISTORY:-1, BANK:TH+1].copy()
    old = np.repeat(hist[:, -1:, BANK:TH+1], FUTURE, axis=1)
    plan = full.copy()
    plan[:, 3:] = plan[:, 2:3]
    removed = plan.copy()
    target = slice(1, 3) if scene == "comp" else slice(0, 1)
    removed[:, :, target] = old[:, :, target]
    commands = dict(H=old, P=plan, F=full, removed=removed)
    motion = np.r_[:BANK, FWD:RIGHT+1]
    results = {"real": truth(tapes)}
    for name in ("M0", "M1"):
        for method, u in commands.items():
            results[name+method] = run(model, hist, u, coupled=name == "M1")
        np.testing.assert_array_equal(results[name+"H"][:, 1, motion], results[name+"P"][:, 1, motion])
        np.testing.assert_array_equal(results[name+"P"][:, :5, motion], results[name+"F"][:, :5, motion])
    difference = (full[:, 3:]-plan[:, 3:]) / [RAD, RAD, 1.]
    return results, np.mean(difference.reshape(-1, 14, 3)**2, axis=1)


def return_distance(x):
    level = abs(x[:, 1:, R]) <= 5*RAD
    ends = level[:, 1:] & level[:, :-1]
    where = ends.argmax(axis=1)+2
    return np.where(ends.any(axis=1), x[np.arange(len(x)), where, N], np.nan)


def supplementary(part, results):
    scene = part.scene.iloc[0]
    out = part[["pair_id", "date", "scene"]].copy()
    for key, x in results.items():
        if key.endswith("removed"):
            continue
        if scene == "entry":
            value = np.repeat(part.sign.values, 2)*prefix(x, 1, YAW)[:, -1, E]
            metric = "right_signed_m"
        elif scene == "exit":
            value, metric = return_distance(x), "return_forward_m"
        else:
            value, metric = x[:, :, V].min(axis=1), "min_tas_mps"
        for s, side in enumerate("AB"):
            out[f"{key}_{side}_{metric}"] = value[s::2]
    return out


def score(scene, part, results, model, seconds):
    def outcomes(x):
        x = prefix(x, seconds, YAW)
        yaw = x[:, -1, YAW].reshape(-1, 2) / RAD
        if scene == "entry":
            return yaw*part.sign.values[:, None]
        if scene == "exit":
            return -abs(yaw)
        return x[:, :, ALT].min(axis=1).reshape(-1, 2)

    out = part[["pair_id", "date", "scene"]].assign(model=model, seconds=seconds)
    a, b = outcomes(results["real"]).T
    delta = a-b
    out["real_A"], out["real_B"], out["delta"] = a, b, delta
    out["real_tie"] = abs(delta) <= TOL
    out["rule_loss"] = cost(delta, 0.)
    for method in "HPF":
        pa, pb = outcomes(results[model+method]).T
        est = pa-pb
        out[method+"_delta"] = est
        out[method+"_tie"] = abs(est) <= TOL
        out[method+"_choice"] = np.where(est < -TOL, "B", "A")
        out[method+"_loss"] = cost(delta, est)
        out[method+"_error"] = abs(est-delta)
    out["rule_gain"] = out.rule_loss-out.P_loss
    out["H_gain"] = out.H_loss-out.P_loss
    if seconds == SCENES[scene][2]:
        pa, pb = outcomes(results[model+"removed"]).T
        out["removed_minus_P"] = cost(delta, pa-pb)-out.P_loss
    return out


def evaluate(blocks, df, pairs):
    scores, supplements, continuation = [], {}, []
    for day, group in pairs.groupby("date"):
        model = fit(blocks, leave_out=day)
        print("Held out", day, len(group), "pairs", flush=True)
        for scene, part in group.groupby("scene"):
            idx = part[["A", "B"]].to_numpy().ravel()
            rows = df.loc[idx, ["block", "k"]].itertuples(index=False, name=None)
            tapes = np.stack([blocks[n].x[k-HISTORY:k+FUTURE+1] for n, k in rows])
            assert tapes.shape == (2*len(part), 16, 13)
            results, mse = replay(model, tapes, scene)
            continuation.append(pd.DataFrame(mse, columns=CHANNELS).assign(date=day, scene=scene))
            supplements.setdefault(scene, []).append(supplementary(part, results))
            for name in ("M0", "M1"):
                for t in TIMES:
                    scores.append(score(scene, part, results, name, t))
    cont = pd.concat(continuation).groupby(["scene", "date"])[CHANNELS].mean()
    save(np.sqrt(cont).reset_index(), "daily_continuation_rmse")
    save(np.sqrt(cont.groupby("scene").mean()).reset_index(), "continuation_rmse")
    for scene, group in supplements.items():
        save(pd.concat(group), scene+"_secondary")
    scores = pd.concat(scores, ignore_index=True)
    assert scores.groupby("pair_id").size().eq(6).all()
    save(scores, "scores")
    return scores


def daily_metrics(g):
    b = g.P_choice == "B"
    m = dict(pairs=len(g), real_ties=g.real_tie.sum(), non_ties=(~g.real_tie).sum(),
             switched=b.sum(), corrected=(g.rule_gain > 0).sum(),
             worsened=(g.rule_gain < 0).sum(), switched_ties=(b & g.real_tie).sum(),
             recovered=g.rule_gain.clip(lower=0).sum(), added=-g.rule_gain.clip(upper=0).sum(),
             rule_gain=g.rule_gain.mean(), H_gain=g.H_gain.mean(),
             both_better=int(g.rule_gain.mean() > 0 and g.H_gain.mean() > 0),
             removed_minus_P=g.removed_minus_P.mean())
    assert m["switched"] == m["corrected"] + m["worsened"] + m["switched_ties"]
    for method in ("rule", "H", "P", "F"):
        loss = g[method+"_loss"]
        m[method+"_L"] = loss.mean()
        m[method+"_correct"] = ((loss == 0) & ~g.real_tie).sum()
        if method != "rule":
            m[method+"_ties"] = g[method+"_tie"].sum()
            m[method+"_MAE"] = g[method+"_error"].mean()
    return m


def summarize(scores):
    keys = ["scene", "model", "seconds"]
    daily = pd.DataFrame([dict(zip(keys+["date"], key), **daily_metrics(g))
                          for key, g in scores.groupby(keys+["date"])])
    save(daily, "daily")
    rows = []
    for key, g in daily.groupby(keys):
        for subset, part in [("all", g), ("no_singletons", g[g.pairs > 1])]:
            if subset != "all" and key[2] != SCENES[key[0]][2]:
                continue
            row = dict(zip(keys, key), subset=subset, days=len(part))
            for c in daily.columns[len(keys)+1:]:
                average = c.endswith(("_L", "_gain", "_MAE")) or c == "removed_minus_P"
                row[c] = part[c].mean() if average else part[c].sum()
            for method in ("rule", "H", "P", "F"):
                row[method+"_accuracy"] = (row[method+"_correct"]/row["non_ties"]
                                           if row["non_ties"] else np.nan)
            rows.append(row)
    summary = pd.DataFrame(rows)
    save(summary, "summary")
    print(summary.to_string(index=False))
    return daily


def plot(daily):
    scenes = [s for s in SCENES if s in set(daily.scene)]
    fig = Figure(figsize=(10, 2.5*len(scenes)), layout="constrained")
    for ax, scene in zip(fig.subplots(len(scenes), 1, squeeze=False)[:, 0], scenes):
        name, model, t, unit = SCENES[scene]
        g = daily[(daily.scene == scene) & (daily.model == model) & (daily.seconds == t)]
        x = np.arange(len(g))
        ax.axhline(0, color="#334155", lw=.9)
        for shift, label, col, color in [(-.19, "规则 − P", "rule_gain", "#14698c"),
                                          (.19, "H − P", "H_gain", "#db762e")]:
            ax.bar(x+shift, g[col], .37, label=label, color=color)
        ax.set_xticks(x, [f"{d[5:]}  (n={n})" for d, n in zip(g.date, g.pairs)])
        ax.set_title(f"{name}    {model} · {t} s", loc="left", fontproperties=FONT, fontsize=13)
        ax.set_ylabel(f"损失减少量 ({unit})", fontproperties=FONT)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), prop=FONT, frameon=False, ncol=2)
    fig.savefig(OUT / "daily_gains.png", dpi=150)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    verify_e1()
    _, blocks, _, _ = dataset()
    origins, frozen = freeze(blocks)
    if len(frozen):
        plot(summarize(evaluate(blocks, origins, frozen)))
