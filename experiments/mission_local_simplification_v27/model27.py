from pathlib import Path
import sys, itertools, hashlib

root = Path(__file__).resolve().parent
v23 = root.parent / "mission_time_sharing_v23"
sys.path.insert(0, str(v23))
import model23 as prev
from model23 import (
    net,
    m,
    torch,
    nn,
    np,
    pd,
    Data,
    SEEDS,
    checkpoint,
    wrapper,
    encode,
    raw,
    physical,
    prefix,
    v16,
    old,
)

prev.L = old.trees / "mission-time-sharing-v23/experiments" / v23.name / "local"
L = root / "local"
L.mkdir(exist_ok=True)
widths = dict(D27A=40, D27B=56, D27C=24)
counts = dict(D27A=87733, D27B=90805, D27C=68341, F=127669, F4=87829, WH=63541)
prior = ["F", "F4", "WH"]
jobs = list(itertools.product(SEEDS, widths))


def path(n, s):
    if n in widths:
        return L / f"{n}_{s}.pt"
    assert n in prior + ["W"]
    return prev.path(n, s)


def restore(n, s):
    if n in prior:
        return prev.restore(n, s)
    ck = checkpoint(path(n, s))
    assert (ck["arm"], ck["seed"], ck["step"], ck["fold"]) == (n, s, 8000, None)
    model = Candidate(n, s, ck["f0"])
    model.load_state_dict(ck["network"])
    return wrapper(model, ck["stats"], ck["clock"]).eval()


class Candidate(net.Forecast):
    def __init__(self, name, seed, f0):
        super().__init__("M14M10_T3", seed, f0)
        self.variant = name
        self.weight = nn.Parameter(torch.zeros(24, 8, widths[name]))
        if name == "D27C":
            del self.init, self.cell

    def parts(self, h, t, o):
        base = self.base
        m = base.base
        origin = h[:, -1, :8]
        ctx = torch.cat([origin, m.enc(h)[1][0]], 1)
        token = m.project(torch.cat([ctx[:, None].expand(-1, 50, -1), t[:, :, :3]], 2)) + m.phase(
            t[:, :, 3:]
        )
        proj = m.output(m.layers(token.transpose(1, 2)).transpose(1, 2))
        r = origin[:, None] + proj
        taps = (
            (h.index_select(1, base.history_indices) * base.mask)
            .flatten(1)[:, None]
            .expand(-1, 50, -1)
        )
        skip = base.readout(torch.cat([taps, taps * base.lead], 2))
        b = torch.cat([r[:, :, :2], r[:, :, 2:5] + skip, r[:, :, 5:]], 2)
        local = torch.cat([b[:, : self.steps], proj[:, : self.steps], t[:, : self.steps]], 2)
        if self.strategy == "T3":
            local = local.detach()
        pieces = []
        if self.variant != "D27A":
            pieces.extend(h[:, j, :8][:, None].expand(-1, 24, -1) for j in (-1, -2))
        pieces.append(local[:, :, :8])
        if self.variant != "D27C":
            start = (
                self.init(h.flatten(1))
                .tanh()[:, None]
                .expand(-1, 24, -1)
                .reshape(1, -1, 32)
                .contiguous()
            )
            pieces.append(self.cell(local.reshape(-1, 1, 23), start)[0].reshape(-1, 24, 32))
        c = torch.einsum("bkd,kod->bko", torch.cat(pieces, 2), self.weight) + self.bias
        pq = self.read(torch.cat([self.periodic(h, t, o), local], 2))
        return b, c + nn.functional.pad(pq, (5, 1))
