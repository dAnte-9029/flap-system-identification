"""Shared causal phase intervention and the 11-input V16 calibration contract."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
V16 = ROOT.parent / "mission_angular_v16"
sys.path.insert(0, str(V16))
from v16 import AB_PHASE, COMBINED, SEEDS, AXES, original, archived, fit, data, ck, grid_phase, wrapper, strata


def dataset(split):
    batch, roster = data(split)
    rows = np.arange(len(roster)) if split == "train" else np.flatnonzero(roster.scope == "new_mission")
    b = {key: value[rows] for key, value in batch.items()}
    r = roster.iloc[rows].reset_index(drop=True)
    b["phase"] = grid_phase(r)
    return b, r, rows


def angle_error(x):
    return torch.atan2(x.sin(), x.cos())


def fold_model(fold):
    checkpoint = torch.load(V16 / "weights" / f"{AB_PHASE}_fold{fold}.pt", weights_only=False, map_location="cpu")
    clock = pd.read_json(V16 / "results" / f"clock{fold}.json", typ="series")
    model = wrapper(AB_PHASE, 17, checkpoint["stats"], clock)
    model.net.load_state_dict(checkpoint["network"])
    return model, checkpoint["stats"]


def clock_inputs(model, controls, phase):
    """Only issuance-time phase/frequency history and the causal control prefix are read."""
    origin = phase[:, -1]
    native = model.angles(controls, origin).float()
    rate = phase[:, :, 1]
    d = angle_error(torch.diff(phase[:, :, 0], dim=1)) / (.02 * 2 * np.pi)
    history = torch.stack([rate[:, -1], rate[:, -5:].mean(1), rate.mean(1), rate[:, -1]-rate[:, 0],
                           d[:, -5:].mean(1), d.mean(1), origin[:, 0].sin(), origin[:, 0].cos()], dim=-1)
    demand = controls[:, 26-model.delay:76-model.delay, 2].double()
    hz = (origin[:, 1:2].double()*model.free + (model.bias + model.gain*demand) @ model.kernel.T).float()
    thrust = controls[:, 26:, 2]
    prefix = thrust.cumsum(1) / torch.arange(1, 51, device=controls.device)
    features = torch.cat([history[:, None].expand(-1, 50, -1), torch.stack([hz, thrust, prefix], dim=-1)], dim=-1)
    return native, features


@torch.no_grad()
def calibrated_forecast(model, state, variant, motion_history, heading_history, controls, phase_history):
    """Frozen C0–C3 deployment. All histories end at the origin."""
    h, u = model.prepare(motion_history, heading_history, controls, phase_history[:, -1], None)
    native, x = clock_inputs(model, controls, phase_history)
    mu, sd, w, bias = [torch.as_tensor(state[key], device=x.device) for key in
                       ("mu", "sd", variant+"_w", variant+"_b")]
    phi = native + ((x-mu)/sd*w).sum(-1) + bias
    return predict(model, {"h": h, "u": u}, phi), phi


@torch.no_grad()
def prepare(model, b):
    args = fit.input_args(b)
    h, u = model.prepare(*args)
    phase = torch.as_tensor(b["phase"][:, :26], device=h.device)
    native, features = clock_inputs(model, args[2], phase)
    measured = torch.as_tensor(b["phase"][:, 26:, 0], device=h.device)
    return dict(h=h, u=u, native=native, measured=measured, x=features,
                y=torch.as_tensor(b["y"][:, 26:], device=h.device))


def at(batch, ids):
    return {k: v[ids] for k, v in batch.items()}


def predict(model, b, phi):
    tape = torch.cat([b["u"], model.features(phi)], dim=-1)
    return model.net(b["h"], tape)*model.ys + model.ym


@torch.no_grad()
def batches(model, b, phi):
    return torch.cat([predict(model, at(b, slice(i,i+256)), phi[i:i+256]) for i in range(0,len(phi),256)])


def scores(rows, name, fold, seed, r, b, model, phi, variant):
    yhat = batches(model, b, phi)
    errors = (yhat - b["y"]).square().cpu().numpy()
    mae = angle_error(phi - b["measured"]).abs().cpu().numpy()
    delta = angle_error(phi - b["native"]).abs().cpu().numpy()
    hz = torch.diff(phi, dim=1) / (.02 * 2 * np.pi)
    native_hz = torch.diff(b["native"], dim=1) / (.02 * 2 * np.pi)
    change = torch.nn.functional.pad(hz-native_hz, (1, 0)).abs().cpu().numpy()
    backwards = torch.nn.functional.pad((hz<=0).float(), (1, 0)).cpu().numpy()
    for (date, flight), ii in r.groupby(["date", "flight"]).indices.items():
        tab = pd.DataFrame(errors[ii].mean(0), columns=AXES)
        tab = tab.assign(name=name, fold=fold, seed=seed, date=date, flight=flight, n=len(ii),
                         variant=variant, lead=np.arange(1,51), phase_mae=mae[ii].mean(0),
                         abs_correction=delta[ii].mean(0), hz_change=change[ii].mean(0),
                         nonpositive_hz=backwards[ii].mean(0))
        rows.append(tab)
    return yhat
