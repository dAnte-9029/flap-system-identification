"""Independent POEM implementation. Time in sample indices, phase in latent radians."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def mlp(a, b, c, p):
    return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Dropout(p), nn.Linear(b, c))


def rotate(z, angle):
    a, b = z.chunk(2, -1)
    c, s = angle.cos().unsqueeze(-1), angle.sin().unsqueeze(-1)
    return torch.cat((a*c-b*s, a*s+b*c), -1)


def grid(length, width, stride):
    starts = torch.arange(0, length-width+1, stride)
    offsets = torch.arange(length)[None]-starts[:, None]
    return offsets, (offsets >= 0) & (offsets < width)


def fuse(candidate, mask):
    # Reject uncovered grids at construction. Choose a finite zero for cancellation.
    s, c = [(a*mask).sum(1)/mask.sum(0) for a in (candidate.sin(), candidate.cos())]
    ambiguous = s.square()+c.square() < 1e-12
    angle = torch.atan2(s.masked_fill(ambiguous, 0), c.masked_fill(ambiguous, 1))
    delta = angle.diff(dim=1)
    small = torch.atan2(delta.sin(), delta.cos())
    return angle[:, :1]+F.pad(small.cumsum(1), (1, 0)), ambiguous


def advance(history, weights):
    return history[:, -1:]+(weights @ history.diff(dim=1)).cumsum(1)


class Poem(nn.Module):
    def __init__(self, length=26, horizon=50, channels=6, marks=6,
                 width=14, stride=4, p=.1):
        super().__init__()
        offsets, mask = grid(length, width, stride)
        if not mask.any(0).all():
            raise ValueError("uncovered phase")
        self.register_buffer("offsets", offsets)
        self.register_buffer("mask", mask)
        self.width, self.stride = width, stride
        self.gain = nn.Parameter(torch.ones(channels))
        self.shift = nn.Parameter(torch.zeros(channels))
        d = 512

        def conv():
            return nn.Conv1d(d, d, 3, padding=1, groups=d)

        self.point = nn.Linear(1, d)
        self.position = nn.Parameter(.02*torch.randn(1, width, d))
        self.local = nn.Sequential(conv(), nn.Conv1d(d, d, 1))
        self.attend = nn.Sequential(*[
            nn.TransformerEncoderLayer(d, 8, 2048, p, "gelu", batch_first=True,
                                       norm_first=True) for _ in range(2)])
        self.pool = nn.Sequential(nn.Linear(2*d, d), nn.LayerNorm(d))
        self.flow = mlp(d, d//2, 1, p)
        self.context = nn.Linear(d, 128)
        self.drift = mlp(5, 128, 128, p)
        self.prompt = nn.Sequential(nn.LayerNorm(128), mlp(128, 128, 128, p),
                                    nn.LayerNorm(128), mlp(128, 128, 1, p), nn.Tanh())
        self.value = nn.Linear(1, d)
        self.embedding = nn.Parameter(.02*torch.randn(1, 1, d))
        self.filter = nn.Sequential(conv(), nn.GELU(), nn.Conv1d(d, d, 1))
        self.update = nn.Sequential(nn.LayerNorm(d), nn.GELU(), nn.Dropout(p))
        self.norm = nn.LayerNorm(d)
        self.mix = nn.Sequential(mlp(length, length, length, p), nn.Dropout(p))
        self.evolve = nn.Sequential(mlp(length, length, length, p), nn.LayerNorm(length))
        self.project = nn.Linear(length, horizon)
        self.decode = nn.Linear(d, 1)
        self.key, self.query = nn.Linear(marks, 64), nn.Linear(marks, 64)
        self.temperature = nn.Parameter(torch.tensor(math.log(math.expm1(.1))))

    def phase(self, traces):
        windows = traces.unfold(1, self.width, self.stride)
        x = self.point(windows.reshape(-1, self.width, 1))+self.position
        x = self.attend(x+self.local(x.transpose(1, 2)).transpose(1, 2))
        rep = self.pool(torch.cat((x.mean(1), x.max(1).values), 1)).view(*windows.shape[:2], -1)
        # Interleaved lanes represented by a separate dimension.
        lanes = F.pad(rep, (0, 0, 0, rep.size(1)%2)).unflatten(1, (-1, 2))
        log = self.flow(lanes).squeeze(-1).clamp(-6, 6)
        speed = log.exp()
        step = 2*self.stride
        tau = (step*speed).cumsum(1)-step*speed
        t = torch.arange(log.size(1), device=x.device, dtype=x.dtype)[None, :, None]*step
        desc = torch.stack((tau, t.expand_as(tau), tau-t, speed, log), -1)
        angle = math.pi*self.prompt(self.context(lanes)+self.drift(desc)).flatten(1)[:, :rep.size(1)]
        # Second flow evaluation retains independent training dropout.
        v = self.flow(rep).clamp(-6, 6).exp()
        start = (v*self.stride).cumsum(1)-v*self.stride
        time = start+v*self.offsets-torch.arange(traces.size(1), device=x.device)
        return fuse(angle.unsqueeze(-1)+(2*math.pi/self.width)*time, self.mask)

    def core(self, values, past, future, diagnostics=False, override=None):
        n, length, channels = values.shape
        mean = values.mean(1, keepdim=True).detach()
        std = (values.var(1, unbiased=False, keepdim=True)+1e-5).sqrt().detach()
        z = (values-mean)/std*self.gain+self.shift
        traces = z.transpose(1, 2).reshape(-1, length)
        angle, bad = self.phase(traces)
        history = angle.view(n, channels, length).transpose(1, 2)
        if override is not None:
            history = override
        x = self.value(traces.unsqueeze(-1))+self.embedding
        x = x+self.update(self.filter(x.transpose(1, 2)).transpose(1, 2))
        x = x+self.mix(self.norm(x).transpose(1, 2)).transpose(1, 2)
        canonical = rotate(x.view(n, channels, length, -1), -history.transpose(1, 2))
        a = canonical.transpose(2, 3)
        a = self.evolve[1](a+self.evolve[0](a))
        features = self.project(a).permute(0, 3, 1, 2)
        q = F.normalize(self.query(future), dim=-1, eps=1e-6)
        k = F.normalize(self.key(past[:, 1:]), dim=-1, eps=1e-6)
        weights = ((F.softplus(self.temperature)+1e-6)*(q @ k.transpose(1, 2))).softmax(-1)
        phi = advance(history, weights)
        y = self.decode(rotate(features, phi)).squeeze(-1)
        y = (y-self.shift)/(self.gain+1e-10)*std+mean
        return (y, weights, phi, history, bad) if diagnostics else y

    def forward(self, state, marks):
        return self.core(state[:, :, 2:], marks[:, :26], marks[:, 26:])
