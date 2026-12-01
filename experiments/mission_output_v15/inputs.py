"""Frozen V1 reconstruction and causal innovation tapes on admitted Mission data."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mission_history_v13"))
from train_history import HistoryModel, fit
from metrics import array, roster
from paths import CACHE as GRID_CACHE
from support import angles, physical, rotate

CACHE = HERE / ".cache"
NATIVE_LEADS = (1, 5, 10)
LOOKBACK = 26
LONG = LOOKBACK + max(NATIVE_LEADS) + 25
ANCHORS = (0, 10, 20, 24)


def restore(fold, device):
    path = HERE.parent / "mission_history_v13" / "weights" / f"full_17_fold{fold}.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["step"] == 8000 and ck["seed"] == 17 and ck["fold"] == fold
    model = HistoryModel("full").to(device).eval()
    model.load_state_dict(ck["network"])
    stats = {k: np.asarray(v, dtype="f4") for k, v in ck["stats"].items()}
    return model, stats


def normalize_history(motion, heading, controls, stats):
    return np.concatenate([
        (motion - stats["ym"]) / stats["ys"], heading,
        (controls - stats["um"]) / stats["us"],
    ], axis=-1)


def tensor(x, model):
    return torch.from_numpy(np.ascontiguousarray(x)).to(model.lead.device)


def tape(controls, stats):
    return np.pad((controls - stats["um"]) / stats["us"], ((0, 0), (0, 0), (0, 4)))


@torch.inference_mode()
def frozen_context(model, stats, motion, heading, controls, archived):
    history = tensor(normalize_history(motion, heading, controls[:, :26], stats), model)
    future = tensor(tape(controls[:, 26:], stats), model)
    context = []
    max_diff = 0.
    for i in range(0, len(motion), 256):
        h, u = history[i:i+256], future[i:i+256]
        context.append(model.base.enc(h)[1][0].cpu().numpy())
        if i == 0:
            base = model(h, u)
            prediction = base.cpu().numpy() * stats["ys"] + stats["ym"]
            max_diff = float(np.max(np.abs(prediction - archived[:len(h)])))
            np.testing.assert_allclose(prediction, archived[:len(h)], atol=1e-4, rtol=1e-4)
            prefix = model.base(h, u[:, :10])
            torch.testing.assert_close(prefix[:, :, 5:], base[:, :10, 5:], atol=5e-6, rtol=5e-6)
    return np.concatenate(context), max_diff


@torch.inference_mode()
def fixed_lead_forecasts(model, stats, grid, origins, available_through):
    """Generate predictions with actual reference replay and issue-time command hold."""
    results = []
    for i in range(0, len(origins), 512):
        issue = origins[i:i+512]
        index = issue[:, None] + np.arange(-25, 1)
        heading_at_issue = angles(grid["q"][issue])[2][:, None]
        motion, yaw = physical(grid, index, heading_at_issue)
        heading = np.stack([np.sin(yaw - heading_at_issue), np.cos(yaw - heading_at_issue)], -1).astype("f4")
        h = tensor(normalize_history(motion, heading, grid["ref"][index-1], stats), model)
        ref = grid["ref"][np.minimum(issue[:, None] + np.arange(10), available_through)]
        held = np.broadcast_to(ref[:, :1], ref.shape)
        controls = np.concatenate([ref, held])
        encoded = tensor(tape(controls, stats), model)
        base = model.base(torch.cat([h, h]), encoded)
        idx = np.asarray(NATIVE_LEADS) - 1
        z = (h.index_select(1, model.history_indices) * model.mask).flatten(1)[:, None]
        z = z.expand(-1, len(idx), -1)
        vel = model.readout(torch.cat([z, z * model.lead[:, idx]], -1))
        base = base[:, idx].clone()
        base[:, :, 2:5] += torch.cat([vel, vel])
        prediction = base.cpu().numpy() * stats["ys"] + stats["ym"]
        actual, _ = physical(grid, np.minimum(issue[:, None] + np.asarray(NATIVE_LEADS), available_through), heading_at_issue)
        replay, hold = np.split(prediction, 2)
        errors = np.stack([actual-replay, actual-hold], axis=1)
        # Store innovations in NED first. Reproject into each later forecast origin.
        errors[..., 2:5] = rotate(errors[..., 2:5], -heading_at_issue[:, :, None])
        assert np.isfinite(errors).all()
        results.append(errors)
    return np.concatenate(results)


def native_innovations(frame, motion, controls, model, stats):
    ids, long_history, innovations = [], [], []
    for (_, _, key), group in frame.groupby(["flight", "segment", "key"], sort=False):
        with np.load(GRID_CACHE / (key + ".npz")) as data:
            grid = {k: data[k] for k in ("time", "q", "rates", "vel", "ref")}
        group = group.sort_values("idx")
        row_ids = group.index.to_numpy()
        index = group.idx.to_numpy()
        np.testing.assert_array_equal(grid["time"][index], group.t_us.to_numpy())
        cuts = np.flatnonzero(np.diff(index) != 10) + 1
        for local in np.split(np.arange(len(group)), cuts):
            admitted = index[local]
            # Each admitted origin certifies [origin-26, origin+50] under V10.
            support_start = admitted[0] - 26
            t = admitted[admitted - LONG >= support_start]
            if len(t) == 0:
                continue
            earliest_issue = t[0] - (LOOKBACK-1) - max(NATIVE_LEADS)
            latest_issue = t[-1] - min(NATIVE_LEADS)
            issue = np.arange(earliest_issue, latest_issue + 1)
            assert issue[0] - 26 >= support_start
            used = grid["time"][issue[0]-26:t[-1]+1]
            assert (np.diff(used) == 20000).all()
            errors = fixed_lead_forecasts(model, stats, grid, issue, t[-1])
            stamp = t[:, None] + np.arange(1-LOOKBACK, 1)
            issue_at_lead = stamp[:, :, None] - np.asarray(NATIVE_LEADS)
            assert (issue_at_lead < stamp[:, :, None]).all() and (stamp <= t[:, None]).all()
            err = errors[issue_at_lead-earliest_issue, :, np.arange(3)]
            # errors[issue, control_mode, delay, axis] -> [window,time,delay,control_mode,axis]
            heading = angles(grid["q"][t])[2][:, None]
            err[..., 2:5] = rotate(err[..., 2:5], heading[:, :, None, None])
            state_index = t[:, None] + np.arange(1-LONG, 1)
            state, _ = physical(grid, state_index, heading)
            u = grid["ref"][state_index-1]
            rows = row_ids[local[-len(t):]]
            np.testing.assert_array_equal(frame.loc[rows, "idx"], t)
            np.testing.assert_allclose(state[:, -26:], motion[rows], atol=1e-5, rtol=1e-5)
            np.testing.assert_array_equal(u[:, -26:], controls[rows, :26])
            ids.append(rows)
            long_history.append(np.concatenate([state, u], -1))
            innovations.append(err)
    ix = np.concatenate(ids)
    order = np.argsort(ix)
    assert len(np.unique(ix)) == len(ix)
    return ix[order], np.concatenate(long_history)[order], np.concatenate(innovations)[order]


def build(fold, device):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"fold{fold}.npz"
    frame = roster("train")
    held = np.flatnonzero(frame.fold == fold)
    assert frame.iloc[held].date.nunique() == 4
    assert not set(frame.iloc[held].date) & set(frame[frame.fold != fold].date)
    plan = HERE.parent / "mission_history_v13" / "weights" / f"plan_17_fold{fold}.npz"
    with np.load(plan) as frozen:
        np.testing.assert_array_equal(frozen["learn"], np.flatnonzero(frame.fold != fold))
    motion = array("train_y")[held]
    ref = array("train_u")[held]
    model, stats = restore(fold, device)
    pred = np.load(HERE.parent / "mission_history_v13" / "predictions" / f"full_17_fold{fold}.npy")
    context, archive_diff = frozen_context(model, stats, motion[:, :26], array("train_head")[held], ref, pred)
    ix, long_history, e = native_innovations(frame.iloc[held].reset_index(drop=True), motion[:, :26], ref, model, stats)
    # Distinct lead bins are not exchanged between online and retrospective tapes.
    assert e.shape == (len(ix), LOOKBACK, 3, 2, 8)
    np.savez(path, rows=held, prediction=pred, context=context, native_ix=ix,
             long_history=long_history, innovation=e, archive_max_diff=archive_diff)
    print(f"fold {fold}: {len(held)} H1 / {len(ix)} H2, archive max diff {archive_diff:.3g}", flush=True)


if __name__ == "__main__":
    device = os.environ.get("V15_PROBE_DEVICE", "cpu")
    if device == "cuda":
        fit.gpu()
    else:
        torch.set_num_threads(3)
    for fold in range(3):
        build(fold, device)
