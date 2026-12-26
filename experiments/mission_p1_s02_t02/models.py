"""CPU raw arrays -> causal features on the model device -> physical six-axis output."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CFG = json.loads(Path(__file__).with_name("synthetic.json").read_text())


def prepare(y, u, phase, held=False, device="cpu", cfg=CFG):
    """y and phase may be longer in a test fixture. Never convert the tail."""
    state = np.asarray(y[:, :26], dtype=float)
    observed = np.asarray(phase[:, :26], dtype=float)
    ref = np.asarray(u[:, :27 if held else 76], dtype=float)
    n = len(state)
    if (state.shape != (n, 26, 8) or observed.shape != (n, 26, 2)
            or ref.shape != (n, 27 if held else 76, 3)):
        raise ValueError("incomplete window")
    if held:
        ref = np.concatenate((ref, ref[:, -1:].repeat(49, 1)), 1)
    c = cfg["clock"]
    delay = c["delay"]
    if not isinstance(delay, int) or not 0 <= delay <= 26:
        raise ValueError("noncausal or unavailable delay")
    theta, hz = observed[:, -1].T
    predicted = np.empty((n, 50, 2))
    for k in range(50):
        target = c["bias"] + c["gain"] * ref[:, 26+k-delay, 2]
        new = c["p"] * hz + (1-c["p"]) * target
        theta = theta + .02*np.pi*(hz+new)
        hz = new
        predicted[:, k, 0], predicted[:, k, 1] = theta, hz
    angle, rate = np.concatenate((observed, predicted), 1).transpose(2, 0, 1)
    marks = np.concatenate((ref, np.stack((np.cos(angle), np.sin(angle), rate), -1)), -1)
    arrays = (state/cfg["state_scale"], (marks-cfg["mark_center"])/cfg["mark_scale"])
    return tuple(torch.as_tensor(x, dtype=torch.float32, device=device) for x in arrays)


class FixedBN(nn.BatchNorm1d):
    def forward(self, x):
        return F.batch_norm(x, self.running_mean, self.running_var,
                            self.weight, self.bias, False, eps=self.eps)


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.skip = nn.Identity() if a == b else nn.Conv1d(a, b, 1)
        self.layers = nn.ModuleList()
        for d in (1, 2, 4, 8):
            layer = nn.Conv1d(a, b, 5, dilation=d)
            nn.init.normal_(layer.weight, std=.01)
            self.layers.append(layer)
            a = b

    def forward(self, x):
        z = self.skip(x)
        for layer in self.layers:
            x = layer(F.pad(x, (4*layer.dilation[0], 0)))
        return z+x


class TCN(nn.Module):
    def __init__(self, channels=15, norm=FixedBN):
        super().__init__()
        self.first = nn.Sequential(Block(channels, 32), norm(32), nn.ReLU())
        self.middle = nn.Sequential(Block(32, 32), norm(32), nn.ReLU())
        self.last = Block(32, 6)

    def core(self, sequence, past):
        a = self.first(sequence)
        return self.last(a+self.middle(a))[:, :, past:]

    def forward(self, state, marks):
        valid = torch.ones_like(state[:, :, :1])
        data = F.pad(torch.cat((state, valid), -1), (0, 0, 0, 50))
        return self.core(torch.cat((data, marks), -1).transpose(1, 2), 26).transpose(1, 2)


class Residual(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.linear = nn.Linear(a, b)
        self.path = nn.Sequential(nn.Linear(a, 64), nn.Tanh(), nn.Linear(64, 64),
                                  nn.Tanh(), nn.Linear(64, b))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, *args):
        z = torch.cat([a.flatten(1) for a in args], 1)
        return self.linear(z)+self.path(z)


def rk4(field, x, u, dt=.020, tau=.020*50):
    def increment(z):
        return field(z, u)*(dt/tau)
    a = increment(x)
    b = increment(x+a/2)
    c = increment(x+b/2)
    d = increment(x+c)
    return x+(a+2*b+2*c+d)/6


class Subnet(nn.Module):
    def __init__(self, continuous=False, past=26, nu=6, ny=6, extra=2):
        super().__init__()
        self.continuous = continuous
        self.f = Residual(10+nu, 10)
        self.h = Residual(10, ny)
        self.encoder = Residual(past*(nu+ny+extra), 10)

    def rollout(self, x, commands):
        future = []
        for u in commands.unbind(1):
            x = rk4(self.f, x, u) if self.continuous else self.f(x, u)
            future.append(x)
        return self.h(torch.cat(future)).view(len(future), len(x), -1).transpose(0, 1)

    def forward(self, state, marks):
        x = self.encoder(marks[:, :26], state[:, :, 2:], state[:, :, :2])
        return self.rollout(x, marks[:, 26:])


class Predictor(nn.Module):
    def __init__(self, core, cfg=CFG):
        super().__init__()
        self.core = core
        self.register_buffer("scale", torch.tensor(cfg["state_scale"][2:], dtype=torch.float32))
        self.cfg = cfg

    def features(self, *raw, held=False):
        return prepare(*raw, held, self.scale.device, self.cfg)

    def predict(self, features):
        return self.core(*features)*self.scale

    def forward(self, *raw, held=False):
        return self.predict(self.features(*raw, held=held))
