"""E8: choose a logged maneuver for a specified signed heading change."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from e45_common import FONT, STEP_US, dataset
from e7_decision import FUTURE, TOL, replay
from study import BANK, HISTORY, RAD, YAW, fit, forward

HERE = Path(__file__).resolve().parent
E7 = HERE / "diagnostics_e7"
OUT = HERE / "diagnostics_e8"
SCENES = {"entry": "转入", "exit": "退出"}
MODELS = ("M0-H", "M0-P", "M1-P", "M0-removed")
METHODS = ("A", "B", "R_all", "R_mode") + MODELS
IDENTITY = ["pair_id", "scene", "date", "mode", "sign", "A_flight", "A_us", "B_flight", "B_us"]


def save(table, stem):
    table.to_csv(OUT / f"{stem}.csv", index=False)


def locate(pairs, blocks):
    # The numeric A/B indices in E7 refer to a different set of origins.
    grid = {}
    for b in blocks:
        for k, us in enumerate(b.t):
            key = (b.flight, us)
            assert key not in grid
            grid[key] = (b, k)
    windows = []
    for row in pairs.itertuples():
        for side in "AB":
            b, k = grid[getattr(row, side+"_flight"), getattr(row, side+"_us")]
            assert (b.date, b.mode) == (row.date, row.mode) and forward(b.x[k])
            assert k >= HISTORY and k + FUTURE < len(b.t)
            interval = slice(k-HISTORY, k+FUTURE+1)
            assert (np.diff(b.t[interval]) == STEP_US).all()
            if row.scene == "exit":
                assert np.sign(b.x[k-3:k, BANK].mean()) == row.sign
            elif side == "A":
                assert np.sign(b.x[k:k+3, BANK].mean()) == row.sign
            windows.append(b.x[interval])
    tapes = np.stack(windows)
    assert tapes.shape == (2*len(pairs), 16, 13)
    return tapes


def endpoints():
    pairs = pd.read_csv(E7 / "pairs.csv", usecols=IDENTITY)
    pairs = pairs[pairs.scene.isin(SCENES)].copy()
    assert pairs.scene.value_counts().to_dict() == {"entry": 66, "exit": 48}
    assert pairs.pair_id.is_unique and set(pairs["mode"]) == {3, 15}
    pairs["cross"] = pairs.A_flight != pairs.B_flight
    assert pairs.groupby("scene").cross.sum().to_dict() == {"entry": 49, "exit": 38}
    _, blocks, _, _ = dataset()
    assert set(pairs.date) == {b.date for b in blocks} and pairs.date.nunique() == 8
    frames = []
    for date, day in pairs.groupby("date"):
        model = fit(blocks, leave_out=date)
        for scene, part in day.groupby("scene"):
            trajectories, _ = replay(model, locate(part, blocks), scene)
            for seconds in (1, 2):
                frame = part.assign(seconds=seconds)
                for name in ("real", "M1-H") + MODELS:
                    x = trajectories[name.replace("-", "")]
                    # truth and run already subtract the initial unwrapped heading.
                    heading = x[:, 5*seconds, YAW].reshape(-1, 2) / RAD
                    a, b = (heading * part.sign.to_numpy()[:, None]).T
                    frame[name+"_A"], frame[name+"_B"] = a, b
                frames.append(frame)
        print("Held out", date, len(day), "pairs", flush=True)
    return pd.concat(frames, ignore_index=True)


def verify_e7(ends):
    old = pd.read_csv(E7 / "scores.csv")
    old = old[old.scene.isin(SCENES) & old.seconds.isin([1, 2])]
    checks = []
    for model in ("M0", "M1"):
        table = ends[["pair_id", "scene", "date", "seconds"]].assign(model=model)

        def legacy(name):
            signed = ends[[name+"_A", name+"_B"]].to_numpy()
            return np.where(ends.scene.to_numpy()[:, None] == "entry", signed, -abs(signed)).T

        table["real_A"], table["real_B"] = legacy("real")
        for method in "HP":
            a, b = legacy(model+"-"+method)
            table[method+"_delta"] = a-b
        checks.append(table)
    key = ["pair_id", "model", "seconds", "scene", "date"]
    rebuilt = pd.concat(checks).set_index(key, verify_integrity=True).sort_index()
    ref = old.set_index(key, verify_integrity=True).sort_index()
    assert len(rebuilt) == 456 and rebuilt.index.equals(ref.index)
    diff = (rebuilt-ref[rebuilt.columns]).abs()
    assert np.isfinite(diff.values).all() and diff.values.max() < TOL
    print("456 E7 rows, max absolute errors", diff.max().to_dict())


def rule(scene, j, k):
    return j >= k if scene == "entry" else j < k  # True chooses A


def date_mean(frame, values):
    # Equal target count within each pair (7, or 1 for a single-goal table).
    by_pair = pd.DataFrame(values).groupby([frame.date.to_numpy(), frame.pair_id.to_numpy()]).mean()
    return by_pair.groupby(level=0).mean().mean().to_numpy()


def calibrate(scene, train):
    choose_a = rule(scene, train.j.to_numpy()[:, None], np.arange(8))
    losses = np.where(choose_a, train.loss_A.to_numpy()[:, None], train.loss_B.to_numpy()[:, None])
    means = date_mean(train, losses)
    tied = np.flatnonzero(means <= means.min()+TOL)
    k = min(tied, key=lambda i: (abs(i-3.5), i))
    return k, means[k]


def thresholds(scene, seconds, frame):
    rows = []
    for date in sorted(frame.date.unique()):
        other = frame[frame.date != date]
        assert other.date.nunique() == 7
        held = frame.date == date
        for mode in (None, 3, 15):
            train = other if mode is None else other[other["mode"] == mode]
            name = "R_all" if mode is None else "R_mode"
            if len(train):
                k, loss = calibrate(scene, train)
            else:
                k, loss = all_k, np.nan
            if mode is None:
                all_k = k
            use = held if mode is None else held & (frame["mode"] == mode)
            frame.loc[use, name+"_k"] = k
            rows.append(dict(scene=scene, seconds=seconds, held_date=date, method=name,
                             mode=mode or "all", k=k, fallback=train.empty,
                             train_days=train.date.nunique(), train_pairs=train.pair_id.nunique(),
                             train_loss=loss, held_pairs=frame.loc[use, "pair_id"].nunique()))
    return rows


def score(ends):
    rows, folds = [], []
    for (scene, seconds), part in ends.groupby(["scene", "seconds"]):
        frame = part.merge(pd.DataFrame({"j": np.arange(7)}), how="cross")
        g = frame.j * seconds * (2.5 if scene == "entry" else 5.)
        frame["goal_deg"] = g
        ea, eb = abs(frame.real_A-g), abs(frame.real_B-g)
        tie = abs(ea-eb) <= TOL
        best = np.minimum(ea, eb)
        frame["oracle_error"] = best
        frame["winner"] = np.where(tie, "tie", np.where(ea < eb, "A", "B"))
        frame["loss_A"] = np.where(tie, 0., ea-best)
        frame["loss_B"] = np.where(tie, 0., eb-best)
        folds.extend(thresholds(scene, seconds, frame))
        for method in METHODS:
            if method in MODELS:
                diff = abs(frame[method+"_A"]-g)-abs(frame[method+"_B"]-g)
                frame["tie_"+method] = abs(diff) <= TOL
                choose_a = diff <= TOL
            elif method.startswith("R_"):
                frame[method+"_k"] = frame[method+"_k"].astype(int)
                choose_a = rule(scene, frame.j, frame[method+"_k"])
            else:
                choose_a = method == "A"
            frame["choice_"+method] = np.where(choose_a, "A", "B")
            frame["error_"+method] = np.where(choose_a, ea, eb)
            frame["loss_"+method] = np.where(choose_a, frame.loss_A, frame.loss_B)
        rows.append(frame.drop(columns=[c for c in ends if c.endswith(("_A", "_B"))
                                        or c.endswith(("_flight", "_us"))]))
    scores = pd.concat(rows, ignore_index=True)
    assert len(scores) == 1596 and scores.groupby(["pair_id", "seconds"]).size().eq(7).all()
    assert not scores.duplicated(["pair_id", "seconds", "goal_deg"]).any()
    assert not scores.isna().any().any()
    save(pd.DataFrame(folds), "thresholds")
    save(scores, "scores")
    return scores


def metrics(frame):
    def mean(values):
        return date_mean(frame, values)[0]

    valid = frame.winner != "tie"
    gain = frame.loss_R_mode-frame["loss_M0-P"]
    changed = frame.choice_R_mode != frame["choice_M0-P"]
    assert ((abs(gain) > TOL) == (valid & changed)).all()
    daily_gain = gain.groupby(frame.date).mean()
    out = dict(pairs=frame.pair_id.nunique(), days=frame.date.nunique(), decisions=len(frame),
               wins_A=(frame.winner == "A").sum(), wins_B=(frame.winner == "B").sum(),
               ties=(~valid).sum(), oracle_mae=mean(frame.oracle_error),
               error_gap=mean(abs(frame.error_A-frame.error_B)),
               disagree=changed.sum(), corrected=(gain > TOL).sum(), worsened=(gain < -TOL).sum(),
               recovered=mean(gain.clip(lower=0)), added=mean((-gain).clip(lower=0)),
               mode_minus_P=mean(gain), P_win_days=(daily_gain > TOL).sum(),
               P_tie_days=(abs(daily_gain) <= TOL).sum(),
               H_minus_P=mean(frame["loss_M0-H"]-frame["loss_M0-P"]),
               removed_minus_P=mean(frame["loss_M0-removed"]-frame["loss_M0-P"]))
    for method in METHODS:
        loss = frame["loss_"+method]
        out["L_"+method] = mean(loss)
        out["mae_"+method] = mean(frame["error_"+method])
        out["accuracy_"+method] = (loss[valid] == 0).mean()
        assert abs(out["mae_"+method]-out["oracle_mae"]-out["L_"+method]) <= TOL
    return out


def aggregate(scores, keys):
    return pd.DataFrame([dict(zip(keys, key), **metrics(part))
                         for key, part in scores.groupby(keys)])


def summarize(scores):
    keys = ["scene", "seconds"]
    full = aggregate(scores, keys)
    # Filter already scored rows; do not change a single held-out decision.
    cross = aggregate(scores[scores.cross], keys)
    summary = pd.concat([full.assign(sample="all"), cross.assign(sample="cross")])
    daily = aggregate(scores, keys+["date"])
    goals = aggregate(scores, keys+["goal_deg"])
    columns = ["L_"+m for m in METHODS]
    for table in (daily, goals):
        np.testing.assert_allclose(table.groupby(keys)[columns].mean(), full[columns], atol=TOL, rtol=0)
    entry = full[full.scene == "entry"]
    np.testing.assert_array_equal(entry[columns[:4]].round(3).values,
                                  [[2.351, 4.550, 1.469, 1.323], [8.014, 8.417, 3.066, 2.390]])
    test = scores[(scores.scene == "entry") & (scores.seconds == 2) & (scores.goal_deg == 15)]
    assert test.winner.value_counts().to_dict() == {"A": 32, "B": 34}
    assert test[test.cross].winner.value_counts().to_dict() == {"A": 25, "B": 24}
    save(summary, "summary")
    save(daily, "daily")
    save(goals, "goals")
    print(summary[keys+["sample", "pairs", "days", "P_win_days", "mode_minus_P"]+columns].to_string(index=False))
    return goals


def decompose(ends, scores):
    # Diagnostics after all decisions have been frozen. Never route on measured order.
    pairs = ends[["scene", "seconds", "date", "pair_id"]].copy()
    real = ends.real_A-ends.real_B
    pred = ends["M0-P_A"]-ends["M0-P_B"]
    pairs["real_tie"] = abs(real) <= TOL
    pairs["order"] = np.select([pairs.real_tie | (abs(pred) <= TOL), real*pred > 0],
                               ["tie", "correct"], default="reversed")
    pairs["mid"] = (ends.real_A+ends.real_B)/2
    pairs["pred_mid"] = (ends["M0-P_A"]+ends["M0-P_B"])/2
    joined = scores.merge(pairs, on=list(pairs.columns[:4]), validate="many_to_one")
    wrong = joined[(joined.order == "correct") & (joined["loss_M0-P"] > TOL)]
    lo = np.minimum(wrong.mid, wrong.pred_mid)
    hi = np.maximum(wrong.mid, wrong.pred_mid)
    assert wrong.goal_deg.between(lo-TOL, hi+TOL).all()
    rows = []
    for (scene, seconds), g in joined.groupby(["scene", "seconds"]):
        total = 0.
        for label in ("correct", "reversed", "tie"):
            mask = g.order == label
            sub = g[mask].drop_duplicates("pair_id")
            contribution = date_mean(g, g["loss_M0-P"].where(mask, 0.))[0]
            total += contribution
            row = dict(scene=scene, seconds=seconds, order=label, pairs=len(sub),
                       real_ties=sub.real_tie.sum(), contribution=contribution,
                       wrong_goals=(g.loc[mask, "loss_M0-P"] > TOL).sum())
            if label == "correct" and len(sub):
                err = sub.pred_mid-sub.mid
                row.update(mid_mae=date_mean(sub, abs(err))[0], mid_bias=date_mean(sub, err)[0])
            rows.append(row)
        assert abs(total-date_mean(g, g["loss_M0-P"])[0]) < TOL
    save(pd.DataFrame(rows), "order")


def plot(goals):
    fig = Figure(figsize=(11, 4.5), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (scene, title) in zip(axes, SCENES.items()):
        g = goals[(goals.scene == scene) & (goals.seconds == 2)]
        for name, color, marker, style in [("R_all", "#64748b", "s", "--"),
                                           ("R_mode", "#017c76", "o", "-"),
                                           ("M0-H", "#9e72ad", "^", ":"),
                                           ("M0-P", "#c44b13", "D", "-"),
                                           ("M1-P", "#24364f", "x", "--")]:
            ax.plot(g.goal_deg, g["L_"+name], color=color, marker=marker, ls=style,
                    label=name, lw=2 if name in ("M0-P", "R_mode") else 1.3, ms=5)
        ax.set_xticks(g.goal_deg)
        ax.set_title(f"{title} · 2 s", fontproperties=FONT, fontsize=14, loc="left")
        ax.set_xlabel("目标航向变化 (°)", fontproperties=FONT, fontsize=11)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("平均选错损失 (°)", fontproperties=FONT, fontsize=11)
    axes[0].legend(frameon=False, ncol=3, loc="upper left")
    fig.savefig(OUT / "goal_loss.png", dpi=160)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ends = endpoints()
    verify_e7(ends)
    save(ends, "endpoints")
    scores = score(ends)
    goals = summarize(scores)
    decompose(ends, scores)
    plot(goals)
