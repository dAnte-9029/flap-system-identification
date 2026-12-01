"""Paired held-date residual diagnostics, physical metrics and figure generation."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.fft import dct, idct

from inputs import CACHE, HERE, NATIVE_LEADS, array, roster, rotate
from metrics import AXES, SEEDS

OUT = HERE / "results"
FIG = HERE / "figures"
AXIS = np.asarray(AXES)
NED_AXES = np.asarray(["roll", "pitch", "vN", "vE", "vD", "p", "q", "r"])
HORIZONS = {"20–100": slice(0, 5), "120–200": slice(5, 10),
            "220–500": slice(10, 25), "520–1000": slice(25, 50)}
FREQ = np.arange(50)/2
BANDS = {"DC": FREQ == 0, "1–4": (FREQ > 0) & (FREQ < 4.5),
         "5–12": (FREQ >= 4.5) & (FREQ < 12.5), "13–25": FREQ >= 12.5}
PHASE_MODELS = ("P0", "HistorySkip", "P2", "HistorySkipPhase")


def strata(frame, history, actual):
    p = actual[:, :, 5]
    amplitude = np.ptp(p, axis=1)
    jump = np.abs(np.diff(np.column_stack([history[:, -1, 5], p]), axis=1)).max(1)
    labels = np.full(len(frame), "ordinary", object)
    for ii in frame.groupby("date").indices.values():
        large = amplitude[ii] >= np.quantile(amplitude[ii], .9)
        abrupt = jump[ii] >= np.quantile(jump[ii], .9)
        labels[ii[large]] = "large"
        labels[ii[abrupt]] = "abrupt"
    return labels, amplitude, jump


def groups(frame, labels):
    for (day, flight), ii in frame.groupby(["date", "flight"]).indices.items():
        yield day, flight, "all", ii
        for kind in ("ordinary", "large", "abrupt"):
            sub = ii[labels[ii] == kind]
            if len(sub):
                yield day, flight, kind, sub


def axes_table(e, err, idx, day, flight, stratum):
    raw = e[idx].astype("f8")
    new = err[idx].astype("f8")
    return pd.DataFrame(dict(
        date=day, flight=flight, stratum=stratum, ms=np.repeat(np.arange(1,51)*20,8),
        axis=np.tile(AXIS, 50), n=len(idx), raw_sum=raw.sum(0).ravel(),
        raw_sse=np.square(raw).sum(0).ravel(), sse=np.square(new).sum(0).ravel(),
        correction_sse=np.square(raw-new).sum(0).ravel(), residual_dot=(raw*(raw-new)).sum(0).ravel(),
    ))


def scores(frame, labels, base, delta):
    tables = []
    coeff0 = dct(base, norm="ortho", axis=1)
    coeff1 = dct(base-delta, norm="ortho", axis=1)
    np.testing.assert_allclose(np.square(coeff0).sum(), np.square(base).sum(), rtol=2e-6)
    records = []
    for band, mask in BANDS.items():
        raw = idct(coeff0*mask[None, :, None], norm="ortho", axis=1).astype("f8")
        err = idct(coeff1*mask[None, :, None], norm="ortho", axis=1).astype("f8")
        raw = np.square(raw)
        err = np.square(err)
        for (day, flight), ii in frame.groupby(["date", "flight"]).indices.items():
            for horizon, sl in {"all": slice(None), **HORIZONS}.items():
                for j, axis in enumerate(AXIS):
                    records.append((day, flight, horizon, band, axis, len(ii),
                                    raw[ii, sl, j].sum(), err[ii, sl, j].sum()))
    for day, flight, stratum, ii in groups(frame, labels):
        tables.append(axes_table(base, base-delta, ii, day, flight, stratum))
    return pd.concat(tables, ignore_index=True), pd.DataFrame(records, columns=[
        "date", "flight", "horizon", "band", "axis", "n", "raw_sse", "sse"])


def skill(table, by):
    keys = ["n", "raw_sum", "raw_sse", "sse"]
    g = table.groupby(by, sort=True)[keys].sum().reset_index()
    centered = g.raw_sse - g.raw_sum**2/g.n
    return g.assign(raw_rmse=np.sqrt(g.raw_sse/g.n), rmse=np.sqrt(g.sse/g.n),
                    skill=1 - g.sse/g.raw_sse,
                    r2=1 - g.sse/centered.where(centered > 1e-14))


def corr(a, b):
    a = a.astype("f8").reshape(len(a), -1)
    b = b.astype("f8").reshape(len(b), -1)
    a -= a.mean(0)
    b -= b.mean(0)
    den = np.linalg.norm(a, axis=0)[:, None] * np.linalg.norm(b, axis=0)
    return (a.T @ b) / den.clip(1e-30)


def correlations(frame, e, target):
    autocorrelation, future, cross = [], [], []
    for day, ii in frame.groupby("date").indices.items():
        f = frame.iloc[ii].reset_index(drop=True)
        for control_mode, mode in enumerate(("replay", "hold")):
            for j, lead in enumerate(NATIVE_LEADS):
                history = e[ii, :, j, control_mode].copy()
                # NED expresses all residuals in a common frame across origins.
                psi = array("train_psi")[f.archive_row.to_numpy()]
                history[:, :, 2:5] = rotate(history[:, :, 2:5], -psi)
                pooled, spans = [], []
                for _, ix in f.groupby(["flight", "segment", "key"]).indices.items():
                    timestamps = f.t_us.to_numpy()[ix, None] + (np.arange(26)-25)*20000
                    ts, unique = np.unique(timestamps.ravel(), return_index=True)
                    v = history[ix].reshape(-1, 8)[unique]
                    pooled.append(v)
                    spans.extend(np.split(v, np.flatnonzero(np.diff(ts) != 20000)+1))
                z = np.concatenate(pooled)
                for a, b in np.ndindex(8, 8):
                    cross.append((day, mode, lead*20, NED_AXES[a], NED_AXES[b], len(z), corr(z[:, a], z[:, b]).item()))
                for lag in range(1, 51):
                    usable = [v for v in spans if len(v) > lag]
                    if not usable:
                        continue
                    past = np.concatenate([v[:-lag] for v in usable])
                    later = np.concatenate([v[lag:] for v in usable])
                    for a, v in enumerate(corr(past, later).diagonal()):
                        autocorrelation.append((day, mode, lead*20, lag*20, NED_AXES[a], len(past), v))
                rel = corr(e[ii, -1, j, control_mode], target[ii]).reshape(8, 50, 8)
                for a, k, b in np.ndindex(*rel.shape):
                    future.append((day, mode, lead*20, (k+1)*20, AXIS[a], AXIS[b], len(ii), rel[a,k,b]))
    return [
        pd.DataFrame(autocorrelation, columns="date mode fixed_ms lag_ms axis n corr".split()),
        pd.DataFrame(future, columns="date mode fixed_ms future_ms source_axis target_axis n corr".split()),
        pd.DataFrame(cross, columns="date mode fixed_ms source_axis target_axis n corr".split()),
    ]


def select_window(labels, amplitude, jump, kind):
    available = np.flatnonzero(labels == kind)
    metric = jump if kind == "abrupt" else amplitude
    return available[np.argsort(metric[available], kind="stable")[len(available)//2]]


def evaluate_probes():
    merged_bands, merged_corr = [], [[], [], []]
    lead_summary, paired_summary, strata_summary, flight_summary = [], [], [], []
    wave, wave_data = [], []
    for fold in range(3):
        with np.load(CACHE / f"fold{fold}.npz") as f:
            frame = roster("train").iloc[f["rows"]].assign(archive_row=f["rows"]).reset_index(drop=True)
            pred = f["prediction"]
            motion = array("train_y")[f["rows"]]
            native = f["native_ix"]
            innovation = f["innovation"]
        actual = motion[:, 26:]
        e = actual - pred
        tags, amplitude, jump = strata(frame, motion[:, :26], actual)
        parts = []
        for study, ii in (("H1", np.arange(len(frame))), ("H2", native)):
            base = e[ii]
            r = frame.iloc[ii].reset_index(drop=True)
            models = [("base", "E0", np.zeros_like(base))]
            models.extend((path.name.split("_", 2)[0],
                           path.stem.split(f"_{study}_", 1)[1].rsplit("_fold", 1)[0], path)
                          for path in sorted(CACHE.glob(f"*_{study}_*_fold{fold}.npy")))
            expected = 15 if study == "H1" else 23
            assert len(models) == expected, (study, fold, len(models))
            for method, name, value in models:
                delta = np.load(value, mmap_mode="r") if isinstance(value, Path) else value
                tabs, bands = scores(r, tags[ii], base, delta)
                key = dict(fold=fold, seed=17, study=study, method=method, model=name)
                parts.append(tabs.assign(**key))
                merged_bands.append(bands.assign(**key))
        flight = pd.concat(parts, ignore_index=True)
        flight.to_parquet(OUT / f"probe_by_flight_fold{fold}.parquet", index=False, compression="zstd")
        flight["horizon"] = pd.cut(flight.ms, [0, 100, 200, 500, 1000], labels=list(HORIZONS)).astype(str)
        identity = ["fold", "seed", "study", "method", "model", "date", "axis"]
        paired_summary.append(skill(flight[flight.stratum == "all"], identity))
        flight_summary.append(skill(flight[flight.stratum == "all"], identity+["flight"]))
        lead_summary.append(skill(flight[flight.stratum == "all"], identity+["ms"]))
        strata_summary.append(skill(flight, identity+["horizon", "stratum"]))
        for bucket, table in zip(merged_corr, correlations(frame.iloc[native], innovation, e[native])):
            bucket.append(table.assign(fold=fold))
        if fold == 2:
            lookup = {k: j for j, k in enumerate(native)}
            h1 = np.load(CACHE / f"short_H1_E4_fold{fold}.npy", mmap_mode="r")
            h2 = np.load(CACHE / f"short_H2_E3_hold_fold{fold}.npy", mmap_mode="r")
            for kind in ("ordinary", "large", "abrupt"):
                i = native[select_window(tags[native], amplitude[native], jump[native], kind)]
                wave.append((kind, actual[i,:,5], pred[i,:,5], pred[i,:,5]+h1[i,:,5],
                             pred[i,:,5]+h2[lookup[i],:,5]))
                wave_data.append(dict(stratum=kind, date=frame.date[i], flight=frame.flight[i],
                                      t_us=frame.t_us[i], row=frame.archive_row[i]))
        print("scored fold", fold, flush=True)

    paired = pd.concat(paired_summary, ignore_index=True)
    paired.to_csv(OUT / "probe_by_date.csv", index=False)
    pd.concat(flight_summary, ignore_index=True).to_csv(OUT / "probe_flight_summary.csv.gz", index=False)
    pd.concat(strata_summary, ignore_index=True).to_csv(OUT / "probe_strata_by_date.csv.gz", index=False)
    lead = pd.concat(lead_summary, ignore_index=True)
    lead.to_csv(OUT / "probe_lead_by_date.csv.gz", index=False)
    skills = skill(paired, ["study", "method", "model", "axis"])
    counts = paired.assign(improved=paired.skill > 0).groupby(["study", "method", "model", "axis"]).improved.sum()
    skills = skills.merge(counts.rename("dates_improved").reset_index())
    skills.to_csv(OUT / "probe_summary.csv", index=False)
    band = pd.concat(merged_bands, ignore_index=True)
    band.to_csv(OUT / "frequency_by_flight.csv.gz", index=False)
    bg = band.groupby(["study", "method", "model", "horizon", "band", "axis"])[["raw_sse", "sse"]].sum().reset_index()
    bg["skill"] = 1-bg.sse/bg.raw_sse
    bg.to_csv(OUT / "frequency_summary.csv", index=False)
    for name, pieces in zip(("autocorr", "future_corr", "cross_channel_corr"), merged_corr):
        pd.concat(pieces, ignore_index=True).to_csv(OUT / f"{name}.csv.gz", index=False)
    pd.DataFrame(wave_data).to_csv(OUT / "probe_waveform_rows.csv", index=False)
    probe_figures(wave, lead, bg)


def probe_figures(wave, lead, band):
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True, layout="constrained")
    ms = np.arange(1,51)*20
    for (name, target, base, h1, h2), (ax, correction) in zip(wave, axes):
        for series, label in zip((target, base, h1, h2), ("Measured", "V1", "Dense history", "History + hold innovations")):
            ax.plot(ms, series, label=label)
        for series, label in zip((target-base, h1-base, h2-base), ("True residual", "Dense correction", "Innovation correction")):
            correction.plot(ms, series, label=label)
        ax.set(ylabel="p (rad/s)", title=name)
        correction.set(ylabel="Correction (rad/s)", title=name)
    for ax in axes[-1]:
        ax.set_xlabel("Lead (ms)")
    axes[0,0].legend(ncols=2, fontsize=8)
    axes[0,1].legend(fontsize=8)
    fig.savefig(FIG / "probe_waveforms.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for study, choices, panel in [("H1", ("E1", "E3", "E4", "E5"), axes[0]),
                                   ("H2", ("E1", "E3_hold", "E3_replay", "E4"), axes[1])]:
        sub = lead[(lead.study == study) & (lead.method == "nonlinear")]
        lines = skill(sub, ["model", "axis", "ms"])
        for ax, letter in zip(panel, "pqr"):
            ax.axhline(0, color="0.6", lw=1)
            for name in choices:
                d = lines[(lines.model == name) & (lines.axis == letter)]
                ax.plot(d.ms, 100*d.skill, label=name)
            ax.set(title=f"{study}  {letter}", xlabel="Lead (ms)", ylabel="Error energy reduction (%)")
        panel[-1].legend(fontsize=8)
    fig.savefig(FIG / "lead_skill.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, axis in zip(axes, "pqr"):
        base = band.query("study=='H2' and method=='base' and horizon=='all' and axis==@axis").set_index("band").loc[list(BANDS)]
        x = np.arange(len(base))
        ax.bar(x, base.raw_sse/base.raw_sse.sum()*100, width=.55, alpha=.35, label="V1 energy share")
        for model in ("E1", "E3_hold", "E3_replay", "E4"):
            d = band.query("study=='H2' and method=='nonlinear' and horizon=='all' and axis==@axis and model==@model").set_index("band")
            ax.plot(x, 100*d.loc[list(BANDS)].skill, marker="o", label=model)
        ax.axhline(0, lw=1, color="0.6")
        ax.set(title=axis, xticks=x, xticklabels=list(BANDS), xlabel="Band (Hz)", ylabel="Percent")
    axes[-1].legend(fontsize=7)
    fig.savefig(FIG / "residual_spectrum.png", dpi=160)
    plt.close(fig)


def model_metrics(experiment):
    if experiment == "phase":
        models = PHASE_MODELS
        candidates = {"P2": "P0", "HistorySkipPhase": "HistorySkip"}
        waveform_axis = 6
        comparison = "HistorySkipPhase"
    else:
        from dense_head import B, AB, AB_PHASE, CONTROL
        models = ("P0", "HistorySkip", B, AB, CONTROL)
        candidates = {B: "P0", AB: "HistorySkip", CONTROL: "HistorySkip"}
        waveform_axis = 5
        comparison = AB
        if experiment == "dense_phase":
            models = (*PHASE_MODELS, AB, AB_PHASE)
            candidates = {"P2": "P0", "HistorySkipPhase": "HistorySkip",
                          AB: "HistorySkip", AB_PHASE: "HistorySkipPhase"}
            comparison = AB_PHASE
    letter = AXIS[waveform_axis]
    correction_baseline = candidates[comparison]
    frame = roster("dev")
    actual = array("dev_y")[:, 26:]
    labels, amplitude, jump = strata(frame, array("dev_y")[:, :26], actual)
    position = array("dev_pos")
    psi = array("dev_psi")
    tables, paired = [], []
    representative = frame.scope.eq("new_mission").to_numpy().nonzero()[0]
    ix = [representative[select_window(labels[representative], amplitude[representative], jump[representative], k)]
          for k in ("ordinary", "large", "abrupt")]
    fig, axs = plt.subplots(3, 2, figsize=(12, 8), sharex=True, layout="constrained")
    ms = np.arange(1,51)*20
    waveform_rows = []
    for seed in SEEDS:
        predictions = {name: (np.load(HERE / "predictions" / f"{name}_{seed}.npy", mmap_mode="r")
                              if name in candidates and name != "P2"
                              else array(f"dev_{name}_{seed}"))
                       for name in models}
        for (scope, date, flight), j in frame.groupby(["scope", "date", "flight"]).indices.items():
            for name, pred in predictions.items():
                diff = actual[j] - pred[j]
                pos = (.02*rotate(pred[j, :, 2:5], -psi[j])).cumsum(1) - position[j]
                coeff = dct(diff, norm="ortho", axis=1)**2
                for stratum in ("all", "ordinary", "large", "abrupt"):
                    m = np.ones(len(j), bool) if stratum == "all" else labels[j] == stratum
                    if not m.any():
                        continue
                    part = diff[m]
                    err = (part**2).mean(0, dtype="f8")
                    p_err = (pos[m]**2).sum(-1).mean(0, dtype="f8")
                    by_horizon = {"wave": slice(None), **HORIZONS}
                    by_horizon.update({str(k): slice(k//20-1,k//20) for k in ms})
                    for horizon, sl in by_horizon.items():
                        a = np.sqrt(err[sl].mean(0))
                        tables.append((scope,date,flight,seed,name,stratum,horizon,int(m.sum()),
                                       *a,np.linalg.norm(a[2:5]),np.linalg.norm(a[5:]),np.sqrt(p_err[sl].mean())))
                    if name in candidates:
                        ref = predictions[candidates[name]][j][m]
                        r, c = actual[j][m]-ref, pred[j][m]-ref
                        for k, axis in zip((5,6,7),"pqr"):
                            for band, mask in BANDS.items():
                                paired.append((scope,date,flight,seed,name,stratum,axis,band,int(m.sum()),
                                               np.square(dct(r[:,:,k], norm="ortho", axis=1)[:,mask]).sum(),
                                               coeff[m][:,mask,k].sum(), (r[:,:,k]*c[:,:,k]).sum(),
                                               (r[:,:,k]**2).sum(), (c[:,:,k]**2).sum()))
        if seed == 17:
            for i, name, (ax, cx) in zip(ix, ("ordinary", "large", "abrupt"), axs):
                ax.plot(ms, actual[i,:,waveform_axis], label=f"Measured {letter}")
                for arm in models:
                    ax.plot(ms, predictions[arm][i,:,waveform_axis], label=arm)
                cx.plot(ms, actual[i,:,waveform_axis]-predictions[correction_baseline][i,:,waveform_axis], label="True reference residual")
                cx.plot(ms, predictions[comparison][i,:,waveform_axis]-predictions[correction_baseline][i,:,waveform_axis],
                        label=f"{comparison} minus {correction_baseline}")
                ax.set(title=name, ylabel=f"{letter} (rad/s)")
                cx.set(title=name, ylabel="Correction (rad/s)")
                waveform_rows.append(dict(stratum=name, seed=seed, date=frame.date[i], flight=frame.flight[i],
                                       t_us=frame.t_us[i], row=i))
    for ax in axs[-1]:
        ax.set_xlabel("Lead (ms)")
    axs[0,0].legend(fontsize=8, ncols=2)
    axs[0,1].legend(fontsize=8)
    fig.savefig(FIG / f"{experiment}_waveforms.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(waveform_rows).to_csv(OUT / f"{experiment}_waveform_rows.csv", index=False)
    df = pd.DataFrame(tables, columns=["scope","date","flight","seed","model","stratum","horizon","n",
                                       *AXES,"v_vec","w_vec","position_vec"])
    df.to_csv(OUT / f"{experiment}_by_flight.csv.gz", index=False)
    cols = AXES + ["v_vec", "w_vec", "position_vec"]
    day = df.groupby(["scope","date","seed","model","stratum","horizon"])[cols].mean().reset_index()
    day.to_csv(OUT / f"{experiment}_by_date.csv.gz", index=False)
    summary = day.groupby(["scope","model","stratum","horizon"])[cols].mean().reset_index()
    summary.to_csv(OUT / f"{experiment}_summary.csv", index=False)
    frequency = pd.DataFrame(paired, columns=(
        "scope date flight seed model stratum axis band n raw_band_sse band_sse dot raw_sse delta_sse").split())
    frequency.to_csv(OUT / f"{experiment}_mechanism.csv.gz", index=False)
    if experiment == "dense_phase":
        formal_frequency(frequency)
    primary = summary.query("scope=='new_mission' and stratum=='all'")
    print(primary.query("horizon=='wave'").to_string(index=False), flush=True)
    fig, panel = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, axis in zip(panel, "pqr"):
        for name in models:
            data = primary[primary.model.eq(name)].set_index("horizon")
            ax.plot(ms, data.loc[ms.astype(str), axis], label=name)
        ax.set(title=axis, xlabel="Lead (ms)", ylabel="RMSE (rad/s)")
    panel[-1].legend(fontsize=7)
    fig.savefig(FIG / f"{experiment}_lead.png", dpi=160)
    plt.close(fig)


def formal_frequency(frequency):
    primary = frequency.query("scope=='new_mission' and stratum=='all'")
    energy = primary.groupby(["model", "axis", "band"])[["raw_band_sse", "band_sse"]].sum()
    skill = 100*(1-energy.band_sse/energy.raw_band_sse)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    contrasts = {"P2": "P2 vs P0", "HistorySkipPhase": "A+Phase vs A",
                 "HistorySkipDenseHead": "A+B vs A",
                 "HistorySkipDenseHeadPhase": "A+B+Phase vs A+Phase"}
    for ax, letter in zip(axes, "pqr"):
        vals = skill.xs(letter, level="axis")
        for model, label in contrasts.items():
            ax.plot(list(BANDS), vals.loc[model, list(BANDS)], marker="o", label=label)
        ax.axhline(0, color="0.6", lw=1)
        ax.set(xlabel="Band (Hz)", ylabel="Error energy reduction (%)", title=letter)
    axes[-1].legend(fontsize=7)
    fig.savefig(FIG / "formal_frequency.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("phase", "dense", "dense_phase", "probes"))
    args = cli.parse_args()
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    if args.stage == "probes":
        evaluate_probes()
    else:
        model_metrics(args.stage)
