"""FWAV 00 E1–E3. Only the offline substitutions use post-origin motion."""
from pathlib import Path

import numpy as np
import pandas as pd

from records import flights
from study import (
    BANK, DT, E, FWD, H, HISTORY, METRICS, R, RAD, RIGHT, TH, V, YAW,
    coverage, fit, outcomes, prepare, report, run, truth, windows, wrap,
)

OUT = Path(__file__).resolve().parent / "diagnostics"
TIMES = (0.5, 1, 2, 3, 4, 6)
CONDITIONS = ("Base", "R", "Y", "V", "YV")
LABELS = ["right_m", "abs_yaw_deg", "min_tas_mps", "drop_m", "climb_mps"]


def prefix(x, seconds, yaw_col):
    """Scoring only. Interpolate a new last row without including the next knot."""
    if seconds == 0.5:
        out = x[:, :4].copy()
        out[:, :, yaw_col] = np.unwrap(out[:, :, yaw_col], axis=1)
        out[:, 3] = (out[:, 2] + out[:, 3]) / 2
        return out
    k = round(seconds / DT)
    assert np.isclose(k * DT, seconds)
    return x[:, :k + 1]


def lateral(model, hist, bank, speed, measured_yaw=None):
    """Return [right displacement, relative heading] with frozen origin drift."""
    coefs, _, scale = model
    init = hist[:, -1]
    if measured_yaw is None:
        prev_bank = hist[:, -2, R]
        dyaw = init[:, YAW] - hist[:, -2, YAW]
        yaw = np.zeros_like(speed, dtype=float)
        for k in range(speed.shape[1] - 1):
            phi = bank[:, k]
            turn = DT * 9.81 * np.tan(phi) / np.maximum(speed[:, k], 3)
            terms = np.column_stack([np.ones(len(phi)), dyaw, turn, phi - prev_bank])
            dyaw = terms @ coefs[2]
            yaw[:, k + 1] = yaw[:, k] + dyaw
            prev_bank = phi
    else:
        yaw = measured_yaw
    drift = init[:, FWD] + 1j * init[:, RIGHT] - scale * init[:, V]
    vg = drift[:, None] + scale * speed * np.exp(1j * yaw)
    ds = 0.5 * DT * (vg[:, :-1] + vg[:, 1:])
    right = np.zeros_like(yaw, dtype=float)
    right[:, 1:] = np.cumsum(ds.imag, axis=1)
    return np.stack([right, yaw], axis=2)


def crossfit(blocks, df, tapes, actual):
    """One fit per date. Never feed substitutions back into run or fit."""
    predictions = {m: np.full_like(actual, np.nan) for m in ("M0", "M1")}
    paths = {(m, c): np.full((len(df), H + 1, 2), np.nan)
             for m in predictions for c in CONDITIONS}
    max_diff = np.zeros(2)
    for date in df.date.unique():
        idx = df.index[df.date == date].to_numpy()
        model = fit(blocks, leave_out=date)
        hist = tapes[idx, :HISTORY + 1]
        refs = tapes[idx, HISTORY:-1, BANK:TH + 1]
        for m, pred in predictions.items():
            base = run(model, hist, refs, coupled=(m == "M1"))
            pred[idx] = base
            roll, tas = base[:, :, R], base[:, :, V]
            replayed = lateral(model, hist, roll, tas)
            original = base[:, :, [E, YAW]]
            np.testing.assert_allclose(replayed, original, atol=1e-10, rtol=0)
            max_diff = np.maximum(max_diff, abs(replayed - original).max(axis=(0, 1)))
            paths[m, "Base"][idx] = original
            # Offline diagnostics. Each path starts from the same two history rows.
            measured = actual[idx]
            paths[m, "R"][idx] = lateral(model, hist, measured[:, :, R], tas)
            paths[m, "Y"][idx] = lateral(model, hist, roll, tas, measured[:, :, YAW])
            paths[m, "V"][idx] = lateral(model, hist, roll, measured[:, :, V])
            paths[m, "YV"][idx] = lateral(model, hist, roll, measured[:, :, V],
                                          measured[:, :, YAW])
    assert all(np.isfinite(a).all() for a in [*predictions.values(), *paths.values()])
    np.testing.assert_array_equal(paths["M0", "YV"], paths["M1", "YV"])
    print("Base max |difference| [m, rad]", max_diff)
    return predictions, paths


def paired_drop(df, pairs, actual, predictions):
    lo, hi = np.asarray(pairs, dtype=int).T
    assert len(lo) == 73 and len(np.unique([lo, hi])) == 2 * len(lo)
    assert df.loc[lo, "class"].eq("low").all() and df.loc[hi, "class"].eq("high").all()
    for col in ("date", "mode"):
        np.testing.assert_array_equal(df.loc[lo, col], df.loc[hi, col])
    result = df.loc[lo, ["date", "mode"]].reset_index(drop=True)
    for side, idx in [("low", lo), ("high", hi)]:
        result[side + "_index"] = idx
        result[side + "_flight"] = df.loc[idx, "flight"].values
        result[side + "_start_us"] = df.loc[idx, "us"].values

    drops = {key: outcomes(a)[:, METRICS.index("drop_m")]
             for key, a in {"real": actual, **predictions}.items()}
    for key, d in drops.items():
        result[f"delta_{key}_m"] = d[hi] - d[lo]
    for m in predictions:
        err = result[f"delta_{m}_m"] - result.delta_real_m
        single = drops[m] - drops["real"]
        np.testing.assert_allclose(err, single[hi] - single[lo], atol=1e-12)
        result[f"error_{m}_m"] = err
        result[f"abs_error_{m}_m"] = abs(err)
    result["abs_error_zero_m"] = abs(result.delta_real_m)
    result["gain_m"] = result.abs_error_M0_m - result.abs_error_M1_m

    day = result.groupby("date")[result.loc[:, "delta_real_m":].columns].mean()
    day.insert(0, "pairs", result.groupby("date").size())
    print("E1 daily\n", day.round(5).to_string())
    for sample in [day, day[day.pairs > 1]]:
        print("days, pairs, M1 wins vs M0 and zero", len(sample), sample.pairs.sum(),
              (sample.gain_m > 0).sum(), (sample.abs_error_M1_m < sample.abs_error_zero_m).sum())
        print(sample.drop(columns="pairs").mean().round(6).to_string())
    return result


def summarize(df, values):
    """Windows within flight, flights within date, dates within class."""
    obs = df[["class", "date", "flight"]].assign(**values)
    g = obs.groupby(["class", "date"])
    counts = g.agg(windows=("flight", "size"), flights=("flight", "nunique"))
    per_flight = obs.groupby(["class", "date", "flight"]).mean()
    daily = per_flight.groupby(level=["class", "date"]).mean()
    total = counts.groupby(level="class").sum().join(daily.groupby(level="class").mean())
    return pd.concat([counts.join(daily).reset_index(), total.reset_index().assign(date="ALL")],
                     ignore_index=True)


def score(df, actual, predictions, paths):
    e2, e3 = [], []
    for t in TIMES:
        observed = prefix(actual, t, YAW)
        target = outcomes(observed)
        for m, pred in predictions.items():
            p = prefix(pred, t, YAW)
            err = outcomes(p) - target
            yaw_error = wrap(p[:, -1, YAW] - observed[:, -1, YAW]) / RAD
            scores = {"direction_mae_deg": abs(yaw_error)}
            for col, delta in zip(LABELS, err.T, strict=True):
                scores[col + "_mae"] = abs(delta)
                scores[col + "_bias"] = delta
            e2.append(summarize(df, scores).assign(model=m, horizon_s=t))
            for c in CONDITIONS:
                end = prefix(paths[m, c], t, 1)[:, -1]
                right = abs(end[:, 0] - observed[:, -1, E])
                metrics = {"right_m_mae": right, "gain_m": abs(err[:, 0]) - right}
                if c in ("Base", "R", "V"):
                    metrics["direction_mae_deg"] = abs(wrap(end[:, 1] - observed[:, -1, YAW])) / RAD
                if c == "Base":
                    np.testing.assert_allclose(right, abs(err[:, 0]), atol=1e-12)
                    np.testing.assert_allclose(metrics["direction_mae_deg"], abs(yaw_error), atol=1e-12)
                e3.append(summarize(df, metrics).assign(model=m, horizon_s=t, condition=c))
    return pd.concat(e2, ignore_index=True), pd.concat(e3, ignore_index=True)


def check_baseline(df, actual, predictions, e2):
    # Independent check against the legacy daily aggregation, without refitting.
    err = np.stack([outcomes(p) - outcomes(actual) for p in predictions.values()], axis=1)
    daily = report(df, err)
    cols = [label + suffix for suffix in ("_mae", "_bias") for label in LABELS]
    for group in sorted(df["class"].unique()):
        for m in predictions:
            old = daily.pop(0)
            subset = e2[(e2["class"] == group) & (e2.model == m) & (e2.horizon_s == 6)]
            new = subset.set_index("date")[cols]
            np.testing.assert_allclose(new.loc[old.index], old, rtol=0, atol=1e-12)
            np.testing.assert_allclose(new.loc["ALL"], old.mean(), rtol=0, atol=1e-12)
    print("6 s matches study.report on every date and macro, atol=1e-12")

    # Read the original published rounded numbers in their table order.
    lines = (OUT.parent / "README.md").read_text().splitlines()
    rows = [s for s in lines if s.startswith("|") and ("| M0 |" in s or "| M1 |" in s)]
    assert len(rows) == 6
    six = e2.query("date == 'ALL' and horizon_s == 6").set_index(["class", "model"])
    mismatches, display_mismatches = [], []
    for i, line in enumerate(rows):
        cells = [s.strip() for s in line.strip("|").split("|")]
        key = (("low", "mid", "high")[i // 2], cells[1])
        for label, cell in zip(LABELS, cells[2:], strict=True):
            for suffix, token in zip(["_mae", "_bias"], cell.split(), strict=True):
                token = token.strip("()").replace("−", "-")
                value = six.loc[key, label + suffix]
                decimals = len(token.split(".")[1])
                tol = 0.5 * 10 ** -decimals
                # study.report prints the macro with .round(4) before publication.
                if abs(np.round(value, 4) - float(token)) > tol + 1e-12:
                    display_mismatches.append((key, label + suffix, token, value))
                if abs(value - float(token)) > tol + 1e-12:
                    mismatches.append((key, label + suffix, token, value))
    print("6 s mismatch vs 60 cells, direct rounding:", mismatches)
    print("6 s outside half last place after legacy four-decimal display:", display_mismatches)


def plot(e2):
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties

    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    fig = Figure(figsize=(11, 5.6), facecolor="white")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.075, right=.97, top=.74, bottom=.19, wspace=.2)
    ink = "#1A354E"
    fig.text(.06, .91, "条件回放误差随预测时域的变化", fontproperties=font, fontsize=19, color=ink)
    fig.text(.06, .84, "同一批 850 个窗口  ·  8 个留出日期等权  ·  分组由完整 6 秒参考决定",
             fontproperties=font, fontsize=11, color="#506579")
    for ax, metric, title in zip(axes, ["direction_mae_deg", "right_m_mae"],
                                 ["方向敏感航向 MAE（°）", "横移 MAE（m）"]):
        for group, label, color in [("high", "大转向", "#bb4823"), ("mid", "中间", "#75669c"),
                                    ("low", "近直飞", "#007e78")]:
            for model, style, marker in [("M0", "-", "o"), ("M1", "--", "x")]:
                rows = e2.query("date == 'ALL' and model == @model and `class` == @group")
                ax.plot(rows.horizon_s, rows[metric], color=color, linestyle=style,
                        marker=marker, ms=7 if model == "M0" else 5, mfc="white",
                        label=label + " " + model, lw=1.8, markeredgewidth=1.4)
        ax.set_title(title, fontproperties=font, fontsize=12, loc="left", color=ink, pad=9)
        ax.set_xlabel("距窗口起点的时间（s）", fontproperties=font, color=ink)
        ax.set_xticks(TIMES, ["0.5", "1", "2", "3", "4", "6"])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.05)
        ax.grid(axis="y", color="#dce5ed")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=ink)
    axes[1].legend(prop=font, framealpha=1, edgecolor="white", ncol=3,
                   loc="upper left", columnspacing=.9, handlelength=1.8)
    fig.text(.06, .036, "圆圈为 M0，叉号为 M1。两模型曲线接近，标记可能重叠。窗口起点不一定是转弯开始。",
             fontproperties=font, fontsize=10, color="#506579")
    fig.savefig(OUT / "horizons.png", dpi=160)


def main():
    blocks = prepare(flights())
    df, tapes = windows(blocks)
    assert df.index.equals(pd.RangeIndex(len(tapes)))
    assert not df.duplicated(["flight", "us"]).any()
    assert df.date.nunique() == 8 and df.flight.nunique() == 41
    assert df["class"].value_counts().to_dict() == {"low": 99, "mid": 296, "high": 455}
    pairs = coverage(df)
    actual = truth(tapes)
    predictions, paths = crossfit(blocks, df, tapes, actual)
    e1 = paired_drop(df, pairs, actual, predictions)
    e2, e3 = score(df, actual, predictions, paths)
    check_baseline(df, actual, predictions, e2)
    OUT.mkdir(exist_ok=True)
    e1.to_csv(OUT / "e1_pairs.csv", index=False, float_format="%.10f")
    for data, file in [(e2, "e2_horizons.csv"), (e3, "e3_substitution.csv")]:
        keys = ["class", "model", "horizon_s"]
        if "condition" in data:
            keys.append("condition")
        keys.append("date")
        assert not data.duplicated(keys).any()
        data.sort_values(keys).to_csv(OUT / file, index=False, float_format="%.10g",
                                      columns=keys + [k for k in data if k not in keys])
    plot(e2)


if __name__ == "__main__":
    main()
