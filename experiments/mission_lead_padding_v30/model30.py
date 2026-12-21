from pathlib import Path
import sys

root = Path(__file__).resolve().parent
v28 = root.parent / "mission_velocity_history_v28"
sys.path.insert(0, str(v28))
import model28 as prev
from model28 import (
    Data, SEEDS, checkpoint, encode, hashlib, net, nn, np, old, pd, physical,
    prefix, raw, torch, v16, wrapper, m,
)
import baselines

assert Path(baselines.__file__).parent == root.parent / "mission_objective"
prev.L = old.trees / "mission-velocity-history-v28/experiments" / v28.name / "local"
L = root / "local"
L.mkdir(exist_ok=True)
prior = ["WH", "B-V24", "F"]
new = ["WH-T", "WH-TR"]
counts = dict(zip(prior + new, [63541, 104629, 127669, 63594, 63594]))


class LeadStack(nn.Sequential):
    """Shared entry to the TCN in both WH.parts and standalone W."""

    def __init__(self, layers, replicate):
        super().__init__(*layers)
        self.replicate = replicate
        self.a = nn.Parameter(torch.zeros(53))
        self.register_buffer("tau", torch.arange(1, 51).float()[None, :, None] / 50,
                             persistent=False)

    def forward(self, x):
        x = x + (self.tau * self.a).transpose(1, 2)
        if not self.replicate:
            return super().forward(x)
        for block in self:
            left = x[:, :, :1].expand(-1, -1, block.pad)
            y = block.conv(torch.cat([left, x], 2))
            x = block.norm((x + block.mix(nn.functional.gelu(y))).transpose(1, 2)).transpose(1, 2)
        return x


def candidate(name, seed, f0):
    assert name in new
    model = old.WH("WH", seed, f0)
    core = model.base.base
    core.layers = LeadStack(core.layers, name == "WH-TR")
    return model


def path(n, s):
    return L / f"{n}_{s}.pt" if n in new else prev.path(n, s)


def restore(n, s):
    if n == "WH":
        return old.restore(n, s)
    if n in prior:
        return prev.restore(n, s)
    ck = checkpoint(path(n, s))
    assert (ck["arm"], ck["seed"], ck["step"], ck["fold"]) == (n, s, 8000, None)
    model = candidate(n, s, ck["f0"])
    model.load_state_dict(ck["network"])
    return wrapper(model, ck["stats"], ck["clock"]).eval()
