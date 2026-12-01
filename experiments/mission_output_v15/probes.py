"""Fold-local multi-lead ridge and matched nonlinear waveform probes."""
import argparse
from itertools import product

import numpy as np
import torch
from scipy.fft import dct
from scipy.linalg import cho_factor, cho_solve
from torch import nn
from torch.nn import functional as F

from inputs import ANCHORS, CACHE, HERE, LONG, array, roster

H1 = {"E1": (), "E2": ("taps",), "E3": ("rates",), "E4": ("motion",),
      "E5": ("motion", "past_u", "prefix")}
H2 = {"E1": ("motion", "past_u", "prefix"),
      "E2_hold": ("hold", "prefix"), "E2_replay": ("replay", "prefix"),
      "E3_hold": ("motion", "past_u", "hold", "prefix"),
      "E3_replay": ("motion", "past_u", "replay", "prefix"),
      "E4": ("long", "prefix")}
SUMMARIES = ("amplitude", "change", "frequency")
WIDTH = 48
STEPS = 600


def summary_features(innovation, name):
    if name == "amplitude":
        return np.concatenate([innovation.mean(1), np.square(innovation).mean(1)**.5,
                               np.abs(innovation).max(1)], -1)
    if name == "change":
        change = np.diff(innovation, axis=1)
        return np.concatenate([change[:, -1], change[:, -5:].mean(1),
                               np.square(change).mean(1)**.5], -1)
    spectrum = np.square(dct(innovation, axis=1, norm="ortho"))
    f = np.arange(26) * (25/26)
    return np.concatenate([np.sqrt(spectrum[:, use].sum(1)/26) for use in (
        f == 0, (f > 0) & (f < 4.5), (f >= 4.5) & (f < 12.5), f >= 12.5)], -1)


def features(history, innovation, keys):
    n, _, width = history.shape
    origin = history[:, -26:]
    state = np.zeros((n, LONG, width), dtype="f4")
    if "long" in keys:
        state[:] = history
    if "motion" in keys:
        state[:, -26:, :8] = origin[:, :, :8]
    if "past_u" in keys:
        state[:, -26:, 8:] = origin[:, :, 8:]
    if "rates" in keys:
        state[:, -26:, 5:8] = origin[:, :, 5:8]
    if "taps" in keys:
        jj = np.asarray(ANCHORS)
        state[:, jj + LONG - 26, :8] = origin[:, jj, :8]
    residual = np.zeros((n, 26, 24), dtype="f4")
    for i, mode in enumerate(("replay", "hold")):
        if mode in keys:
            residual[:] = innovation[:, :, :, i].reshape(n, 26, 24)
        for name in SUMMARIES:
            if f"{mode}_{name}" in keys:
                return np.column_stack([state.reshape(n, -1),
                                        summary_features(innovation[:, :, :, i].reshape(n, 26, 24), name)])
    return np.column_stack([state.reshape(n, -1), residual.reshape(n, -1)])


def scale(value, learn, axis=0):
    fit = value[learn]
    center = fit.mean(axis=axis, dtype="f8").astype("f4")
    std = fit.std(axis=axis, dtype="f8").astype("f4").clip(1e-5)
    return (value-center)/std, center, std


def ridge(static, public, control, target, learn, val):
    active = static[learn].std(0) > 1e-6
    x_static, center, std = scale(static[:, active], learn)
    x_fit_static, x_val_static = x_static[learn], x_static[val]
    coeffs = []
    delta = np.empty_like(target[val])
    for k in range(50):
        x = np.column_stack([public[:, k], control[:, :k+1].reshape(len(control), -1)])
        x, mu, sd = scale(x, learn)
        x_fit = np.column_stack([x_fit_static, x[learn]])
        x_eval = np.column_stack([x_val_static, x[val]])
        y = target[learn, k]
        offset = y.mean(0)
        cov = x_fit.T @ x_fit
        cov.flat[::len(cov)+1] += .05 * len(x_fit)
        coef = cho_solve(cho_factor(cov, check_finite=False), x_fit.T @ (y-offset), check_finite=False)
        delta[:, k] = x_eval @ coef + offset
        coeffs.append((mu, sd, coef, offset))
    return delta, dict(active=active, center=center, std=std, leads=coeffs)


class WaveProbe(nn.Module):
    """Same width and chronological feature positions for all input masks."""

    def __init__(self, static_width, public_width):
        super().__init__()
        self.history = nn.Linear(static_width, WIDTH)
        self.context = nn.Linear(public_width, WIDTH, bias=False)
        self.prefix = nn.Conv1d(3, 12, 5)
        self.decode = nn.Sequential(nn.Linear(WIDTH + 24 + 2, WIDTH), nn.GELU(), nn.Linear(WIDTH, 8))
        self.register_buffer("count", torch.arange(1, 51).reshape(1, 50, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, static, public, control):
        control = F.gelu(self.prefix(F.pad(control.transpose(1, 2), (4, 0)))).transpose(1, 2)
        lead = (self.count / 50).expand(len(static), -1, -1)
        feature = F.gelu(self.history(static)[:, None] + self.context(public))
        return self.decode(torch.cat([feature, control, control.cumsum(1)/self.count, lead, lead.square()], -1))


def nonlinear(static, public, control, target, learn, val, device, short):
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    x, xm, xs = scale(static, learn)
    p, pm, ps = scale(public, learn, (0, 1))
    u, um, us = scale(control, learn, (0, 1))
    y, ym, ys = scale(target, learn, (0, 1))
    packed = [torch.from_numpy(z).to(device) for z in (x, p, u, y)]
    net = WaveProbe(x.shape[-1], p.shape[-1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    logs = []
    for step in range(1, STEPS+1):
        batch = rng.choice(learn, 128)
        opt.zero_grad(set_to_none=True)
        h, ctx, ctl, residual = [z[batch] for z in packed]
        predicted = net(h, ctx, ctl)
        if short:
            loss = F.mse_loss(predicted[:, :10, 5:], residual[:, :10, 5:])
        else:
            loss = F.mse_loss(predicted, residual)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            logs.append(float(loss.detach()))
    with torch.inference_mode():
        # Exact control-prefix invariance for the learned readout.
        h, ctx, ctl = [z[val[:8]] for z in packed[:3]]
        unmodified = net(h, ctx, ctl)
        ctl[:, 13:] += 2
        torch.testing.assert_close(net(h, ctx, ctl)[:, :13], unmodified[:, :13], atol=2e-6, rtol=2e-6)
        out = np.concatenate([net(*[z[batch] for z in packed[:3]]).cpu().numpy()
                              for batch in np.array_split(val, (len(val)+255)//256)])
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    out = out*ys+ym
    if short:
        out[:, 10:] = 0
        out[:, :, :5] = 0
    return out, dict(network=state, norms=(xm, xs, pm, ps, um, us, ym, ys),
                           losses=logs, steps=STEPS, parameters=sum(v.numel() for v in net.parameters()))


def run_fold(fold, algorithm, device):
    with np.load(CACHE / f"fold{fold}.npz") as f:
        frozen = {k: f[k] for k in f.files}
    frame = roster("train").iloc[frozen["rows"]].reset_index(drop=True)
    obs = array("train_y")[frozen["rows"]]
    ref = array("train_u")[frozen["rows"]]
    pred = frozen["prediction"]
    context = np.broadcast_to(frozen["context"][:, None], (len(frame), 50, 16))
    common = np.concatenate([pred, context], axis=-1)
    target = obs[:, 26:] - pred
    full_h = np.concatenate([obs[:, :26], ref[:, :26]], -1)
    future = ref[:, 26:]
    native = frozen["native_ix"]
    h1 = (frame, full_h, None, common, future, target, H1)
    h2_spec = H2.copy()
    if algorithm == "ridge":
        h2_spec.update({f"E3_{mode}_{label}": ("motion", "past_u", "prefix", f"{mode}_{label}")
                        for mode, label in product(("hold", "replay"), SUMMARIES)})
    h2 = (frame.iloc[native].reset_index(drop=True), frozen["long_history"], frozen["innovation"],
          common[native], future[native], target[native], h2_spec)

    weights_dir = CACHE / "probe_weights"
    weights_dir.mkdir(exist_ok=True)
    for experiment, packet in (("H1", h1), ("H2", h2)):
        rows, hist, innovation, public, control, residual, specs = packet
        day = rows.date.to_numpy()
        for name, keys in specs.items():
            short_models = {"H1": ("E1", "E2", "E3", "E4"), "H2": ("E1", "E3_hold", "E3_replay", "E4")}
            if algorithm == "short" and name not in short_models[experiment]:
                continue
            label = f"{algorithm}_{experiment}_{name}_fold{fold}"
            path = CACHE / (label + ".npy")
            weight_path = weights_dir / (label + ".pt")
            if path.exists() and weight_path.exists():
                continue
            x = features(hist, innovation, keys)
            tape = control if "prefix" in keys else np.zeros_like(control)
            correction = np.empty_like(residual)
            models = {}
            for date in sorted(set(day)):
                learn = np.flatnonzero(day != date)
                held = np.flatnonzero(day == date)
                assert rows.iloc[learn].date.nunique() == 3
                if algorithm == "ridge":
                    correction[held], models[date] = ridge(x, public, tape, residual, learn, held)
                else:
                    correction[held], models[date] = nonlinear(x, public, tape, residual, learn, held, device, algorithm == "short")
            assert np.isfinite(correction).all()
            torch.save(models, weight_path)
            np.save(path, correction)
            print(label, (1 - ((residual-correction)**2).mean((0, 1))/(residual**2).mean((0, 1)))[5:], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("algorithm", choices=("ridge", "nonlinear", "short"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.device == "cuda":
        from train_history import fit
        fit.gpu()
    else:
        torch.set_num_threads(3)
    for f in range(3):
        run_fold(f, args.algorithm, args.device)
