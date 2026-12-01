"""Short-lead dense angular residual head and paired capacity control."""
import argparse

import torch
from torch import nn

from phase_combination import HistoryModel, fit, train_arms

B = "DenseHead"
AB = "HistorySkipDenseHead"
CONTROL = "HistorySkipTapCapacity"
AB_PHASE = "HistorySkipDenseHeadPhase"
LEADS = 10


class DenseCorrection(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.baseline = fit.network("P0") if name == B else HistoryModel("full")
        self.capacity_control = name == CONTROL
        # Raw eight-axis series and the contemporaneous eight baseline outputs.
        self.weight = nn.Parameter(torch.zeros(LEADS, 3, 26*8+8))
        self.bias = nn.Parameter(torch.zeros(LEADS, 3))
        if self.capacity_control:
            knots = torch.tensor([0, 10, 20, 24, 25])
            grid = torch.arange(26)
            hi = torch.searchsorted(knots, grid, right=True).clamp(max=len(knots)-1)
            lo = hi-1
            fraction = (grid-knots[lo])/(knots[hi]-knots[lo])
            self.register_buffer("lo", knots[lo])
            self.register_buffer("hi", knots[hi])
            self.register_buffer("mix", fraction.reshape(1, -1, 1))

    def waveform(self, history):
        wave = history[:, :, :8]
        if self.capacity_control:
            a = wave.index_select(1, self.lo)
            b = wave.index_select(1, self.hi)
            wave = torch.lerp(a, b, self.mix)
        return wave

    def correction(self, waveform, prediction):
        h = waveform.flatten(1)[:, None].expand(-1, LEADS, -1)
        z = torch.cat([h, prediction[:, :LEADS]], -1)
        return torch.einsum("bkd,kod->bko", z, self.weight) + self.bias

    def forward(self, history, tape):
        base = self.baseline(history, tape)
        corrected = torch.cat([base[:, :LEADS, :5], base[:, :LEADS, 5:]+self.correction(self.waveform(history), base)], -1)
        return torch.cat([corrected, base[:, LEADS:]], 1)


def build(name):
    return DenseCorrection(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", action="store_true")
    args = parser.parse_args()
    names = (AB_PHASE,) if args.phase else (B, AB, CONTROL)
    train_arms({name: (lambda name=name: build(name), "P2" if args.phase else "P0") for name in names})
