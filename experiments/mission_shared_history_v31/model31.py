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

prev.L = old.trees / "mission-velocity-history-v28/experiments" / v28.name / "local"
L = root / "local"
L.mkdir(exist_ok=True)
R, A, B, C = "B-V24", "V31-A", "V31-B", "V31-C"
prior = [R, "F"]
new = [A, B, C]
counts = {R: 104629, A: 99157, B: 94325, C: 88853, "F": 127669}


class Candidate(prev.Candidate):
    def __init__(self, name, seed, f0):
        assert name in new
        super().__init__(R, seed, f0)
        if name in (B, C):
            del self.init
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                self.init_shared = nn.Linear(16, 32)
        if name in (A, C):
            del self.cell

    def states(self, h, e, local):
        if hasattr(self, "init_shared"):
            z = self.init_shared(e.detach()).tanh()
        else:
            z = self.init(h.flatten(1)).tanh()
        state = z[:, None].expand(-1, 24, -1)
        if not hasattr(self, "cell"):
            return state
        start = state.reshape(1, -1, 32).contiguous()
        return self.cell(local.reshape(-1, 1, 23), start)[0].reshape(-1, 24, 32)

    def parts(self, h, t, o):
        base = self.base
        m = base.base
        origin = h[:, -1, :8]
        e = m.enc(h)[1][0]
        ctx = torch.cat([origin, e], 1)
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
        local = torch.cat([b[:, :24], proj[:, :24], t[:, :24]], 2).detach()
        state = self.states(h, e, local)
        taps = [h[:, j, :8][:, None].expand(-1, 24, -1) for j in (-1, -2)]
        inputs = torch.cat([*taps, local[:, :, :8], state], 2)
        c = torch.einsum("bkd,kod->bko", inputs, self.weight) + self.bias
        pq = self.read(torch.cat([self.periodic(h, t, o), local], 2))
        c = c + nn.functional.pad(pq, (5, 1))
        return b, c + nn.functional.pad(self.history(h), (2, 3))


def path(n, s):
    return L / f"{n}_{s}.pt" if n in new else prev.path(n, s)


def restore(n, s):
    if n in prior:
        return prev.restore(n, s)
    ck = checkpoint(path(n, s))
    assert (ck["arm"], ck["seed"], ck["step"], ck["fold"]) == (n, s, 8000, None)
    model = Candidate(n, s, ck["f0"])
    model.load_state_dict(ck["network"])
    return wrapper(model, ck["stats"], ck["clock"]).eval()
