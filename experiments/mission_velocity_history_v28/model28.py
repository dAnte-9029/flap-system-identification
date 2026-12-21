from pathlib import Path
import sys

root = Path(__file__).resolve().parent
v27 = root.parent / "mission_local_simplification_v27"
sys.path.insert(0, str(v27))
import model27 as prev
from model27 import (
    Data, SEEDS, checkpoint, encode, hashlib, net, nn, np, old, pd, physical,
    prefix, raw, torch, v16, wrapper, m,
)

prev.L = old.trees / "mission-local-simplification-v27/experiments" / v27.name / "local"
L = root / "local"
L.mkdir(exist_ok=True)
prior = ["F", "F4", "B"]
sizes = {"B-V4": 4, "B-V24": 24}
counts = dict(F=127669, F4=87829, B=90805, **{"B-V4": 93109, "B-V24": 104629})


def path(n, s):
    if n in sizes:
        return L / f"{n}_{s}.pt"
    return prev.path("D27B" if n == "B" else n, s)


class Candidate(prev.Candidate):
    def __init__(self, name, seed, f0):
        super().__init__("D27B", seed, f0)
        self.velocity = nn.Parameter(torch.zeros(sizes[name], 3, 192))
        if sizes[name] == 4:
            s = torch.arange(1, 25, dtype=torch.float64) / 25
            self.register_buffer("basis", torch.stack([
                (1-s)**3, 3*s*(1-s)**2, 3*s*s*(1-s), s**3
            ], 1).float())

    def history(self, h):
        x = h[:, :24, :8].flatten(1)
        v = nn.functional.linear(x, self.velocity.flatten(0, 1)).view(len(x), -1, 3)
        return self.basis @ v if hasattr(self, "basis") else v

    def parts(self, h, t, o):
        b, c = super().parts(h, t, o)
        return b, c + nn.functional.pad(self.history(h), (2, 3))


def restore(n, s):
    if n in prior:
        return prev.restore("D27B" if n == "B" else n, s)
    ck = checkpoint(path(n, s))
    assert (ck["arm"], ck["seed"], ck["step"], ck["fold"]) == (n, s, 8000, None)
    model = Candidate(n, s, ck["f0"])
    model.load_state_dict(ck["network"])
    return wrapper(model, ck["stats"], ck["clock"]).eval()
