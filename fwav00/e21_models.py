"""Closed-loop 200 ms dynamics, state [roll,pitch,TAS,climb,relative yaw]."""
import random
import numpy as np
import torch
from torch import nn


def grey_columns(x, dx, u, last):
    r, p, v, w, _ = x.T
    dr, dp, dv, dw, dy = dx.T
    b, e, h = u.T
    bl, el, hl = last.T
    longitudinal = np.column_stack([v, w, p, dv, dw, dp, e, el, h, hl, 1 - np.cos(r)])
    return [
        np.column_stack([dr, b - r, bl - r]),
        np.column_stack([dp, e - p, el - p, h, v]),
        longitudinal,
        longitudinal,
        np.column_stack([dy, dr, 0.2 * 9.81 * np.tan(r) / v]),
    ]


def fit_g(t, modes, weights):
    last, x, nxt = [t[:, i : i + 10].reshape(-1, 8) for i in (4, 5, 6)]
    assert (x[:, 2] > 0).all() and (abs(x[:, :2]) < np.pi / 2).all()
    design = grey_columns(x[:, :5], (x - last)[:, :5], x[:, 5:], last[:, 5:])
    w = np.repeat(weights / 10, 10)
    mode = np.repeat(modes, 10) == 15
    intercept = np.column_stack([~mode, mode]).astype(float)
    fits = []
    for a, y in zip(design, (nxt - x)[:, :5].T):
        center = np.stack([np.average(a[ix], axis=0, weights=w[ix]) for ix in [~mode, mode]])
        z = a - intercept @ center
        scale = np.sqrt(w @ (z * z))
        constant = np.logical_and.reduce([np.ptp(a[ix], axis=0) == 0 for ix in [~mode, mode]])
        scale[constant] = 1
        z[:, constant] = 0
        mat = np.column_stack([intercept, z / scale]) * np.sqrt(w[:, None])
        coef, _, rank, _ = np.linalg.lstsq(
            mat, y * np.sqrt(w), rcond=max(mat.shape) * np.finfo(float).eps
        )
        beta = coef[2:] / scale
        fits.append(
            dict(rank=int(rank), coef=np.r_[coef[:2] - center @ beta, beta], center=center, scale=scale)
        )
    return fits


def network():
    return nn.Sequential(nn.Linear(25, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 5))


def tensor(a):
    return torch.as_tensor(a, dtype=torch.float32)


def advance(net, stats, x, lag, delta, u, mode):
    mu, sd, bias, gain = stats
    now = torch.cat((x[:, :4], delta, u), 1)
    frames = torch.cat((lag, now[:, None]), 1)
    inputs = torch.cat((((frames - mu) / sd).flatten(1), mode), 1)
    change = bias + gain * net(inputs)
    return x + change, frames[:, 1:], change[:, 4:]


def scales(t, w):
    # Each of the three positions contributes equally to shared input moments.
    delta = np.diff(t[:, :, :5], axis=1)
    frame = np.concatenate((t[:, 3:15, :4], delta[:, 2:14, 4:], t[:, 3:15, 5:]), 2)
    a = np.stack([frame[:, j : j + 10] for j in range(3)], 1).reshape(len(t), 30, 8)

    def moments(v):
        mean = w @ v.mean(1)
        sd = np.sqrt(w @ ((v - mean) ** 2).mean(1))
        return mean, sd.clip(1e-6)

    rms = np.sqrt(np.einsum("i,ijk->jk", w, (t[:, 6:, :5] - t[:, 5:6, :5]) ** 2)).clip(1e-6)
    return (*moments(a), *moments(delta[:, 5:])), rms


def fit(df, t):
    random.seed(21)
    np.random.seed(21)
    torch.manual_seed(21)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    days, idx, count = np.unique(df.day, return_inverse=True, return_counts=True)
    w = 1 / (len(days) * count[idx])
    g = fit_g(t, df["mode"].values, w)
    values, rms = scales(t, w)
    stats = list(map(tensor, values))
    norm = tensor(rms)
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    order = np.argsort(idx, kind="stable")
    offsets = count.cumsum() - count
    data = tensor(t)
    mode = tensor((df["mode"].values == 15)[:, None])
    losses = []
    for _ in range(1000):
        d = np.random.randint(len(days), size=128)
        ix = order[offsets[d] + np.random.randint(count[d])]
        batch = data[ix]
        indicator = mode[ix]
        x = batch[:, 5, :5]
        lag = torch.cat(
            (batch[:, 3:5, :4], batch[:, 3:5, 4:5] - batch[:, 2:4, 4:5], batch[:, 3:5, 5:]), 2
        )
        dy = batch[:, 5, 4:5] - batch[:, 4, 4:5]
        path = []
        for u in batch[:, 5:15, 5:].unbind(1):
            x, lag, dy = advance(net, stats, x, lag, dy, u, indicator)
            path.append(x)
        pred = torch.stack(path, 1)
        if not (
            torch.isfinite(pred).all()
            and (pred[:, :, 2] > 0).all()
            and (pred[:, :, :2].abs() < torch.pi / 2).all()
        ):
            raise FloatingPointError(f"invalid training trajectory at update {len(losses)+1}")
        loss = (((pred - batch[:, 6:, :5]) / norm) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
    bounds = np.stack([f(t[:, 5:15, :4], axis=(0, 1)) for f in [np.min, np.max]])
    return dict(
        G=g,
        N=net.state_dict(),
        stats=values,
        rms=rms,
        loss=losses,
        bounds=bounds,
        train=df.index.values,
        days=days,
    )


def valid(x):
    return bool(np.isfinite(x).all() and x[2] > 0 and max(abs(x[:2])) < np.pi / 2)


class Model:
    def __init__(self, fit, name):
        self.name = name
        self.g = fit["G"]
        if name == "N":
            self.net = network()
            self.net.load_state_dict(fit["N"])
            self.net.eval()
            self.stats = list(map(tensor, fit["stats"]))

    def reset(self, history, mode):
        x, u = history
        assert x.shape == (6, 5) and u.shape == (5, 3) and mode in (3, 15)
        self.mode = int(mode == 15)
        self.x = x[-1].copy()
        self.x[4] = 0.0
        self.dx = x[-1] - x[-2]
        self.last = u[-1].copy()
        self.ok = valid(self.x)
        if self.name == "N":
            self.lag = tensor(np.column_stack([x[-3:-1, :4], np.diff(x[-4:-1, 4]), u[-2:]])[None])
            self.x = self.x.astype("f")
        return self

    @torch.no_grad()
    def step(self, u):
        if not self.ok:
            raise ValueError("invalid initial or stopped state")
        if self.name == "G":
            cols = grey_columns(self.x[None], self.dx[None], u[None], self.last[None])
            self.dx = np.array(
                [b[self.mode] + a[0] @ b[2:] for a, f in zip(cols, self.g) for b in [f["coef"]]]
            )
            self.last = u.copy()
            self.x = self.x + self.dx
        else:
            x, self.lag, dy = advance(
                self.net,
                self.stats,
                tensor(self.x[None]),
                self.lag,
                tensor(self.dx[None, 4:]),
                tensor(u[None]),
                tensor([[self.mode]]),
            )
            self.dx[4] = dy.item()
            self.x = x[0].numpy()
        self.ok = valid(self.x)
        return self.x.copy(), self.ok

    def rollout(self, history, mode, commands):
        self.reset(history, mode)
        path = np.full((len(commands), 5), np.nan)
        for j, u in enumerate(commands):
            if not self.ok:
                break
            path[j], _ = self.step(u)
        return path, self.ok
