from pathlib import Path
import sys, hashlib, itertools

root = Path(__file__).resolve().parent
V24 = root.parent / "mission_boundary_propagation_v24"
V25 = root.parent / "mission_propagation_cross_date_v25"
sys.path.insert(0, str(V24))
import core24 as v24
from core24 import (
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
    digest,
    boot,
    v16,
    old,
    prev,
)

v24.L = old.trees / "mission-boundary-propagation-v24/experiments" / V24.name / "local"
L = root / "local"
L.mkdir(exist_ok=True)
prior = ["S24", "F24", "S4", "F4"]
new = [n + "d" for n in prior]
models = prior + new
jobs = list(itertools.product(SEEDS, new))


def alias(n):
    return "F" if n == "F24" else n


def path(n, s):
    return L / f"{n}_{s}.pt" if n in new else v24.path(alias(n), s)


def pred(n, s):
    return path(n, s).with_suffix(".npy") if n in new else v24.pred(alias(n), s)


def template(n, s, f0):
    if n == "S4":
        return v24.Shared(n, s, f0)
    if n == "F4":
        return prev.Shared(n, s, f0)
    return net.Forecast(old.names[alias(n)], s, f0)


def psi(t, o):
    delta = torch.atan2(t[:, :24, 4], t[:, :24, 3]) - o[:, :1]
    angle = torch.stack([delta * i for i in range(1, 5)], 2)
    return torch.cat([angle.cos(), angle.sin()], 2)


class Matched(net.Forecast):
    def __init__(self, name, s, f0):
        assert name in new
        n = name[:-1]
        super().__init__(old.names["S" if n == "S24" else "F"], s, f0)
        if n in ("S4", "F4"):
            # Use the exact V23 constructor via SharedMatched, never this branch.
            raise ValueError(name)
        self.expand_read()

    def expand_read(self):
        layer = self.read[0]
        layer.weight = nn.Parameter(nn.functional.pad(layer.weight.detach(), (0, 8)))
        layer.in_features = 79

    def affine(self, x):
        return torch.einsum("bkd,kod->bko", x, self.weight) + self.bias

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
        start = (
            self.init(h.flatten(1))
            .tanh()[:, None]
            .expand(-1, self.steps, -1)
            .reshape(1, -1, 32)
            .contiguous()
        )
        state = self.cell(local.reshape(-1, 1, 23), start)[0].reshape(-1, self.steps, 32)
        inputs = torch.cat(
            [h[:, :, :8].flatten(1)[:, None].expand(-1, self.steps, -1), local[:, :, :8], state], 2
        )
        c = self.affine(inputs)
        if self.mode != "M2":
            pq = self.read(torch.cat([self.periodic(h, t, o), local, psi(t, o)], 2))
            c = c + nn.functional.pad(pq, (5, 1))
        return b, c


class SharedMatched(prev.Shared):
    parts = Matched.parts

    def __init__(self, name, s, f0):
        assert name in ("S4d", "F4d")
        super().__init__("F4", s, f0)
        if name == "S4d":
            self.mode = "M4"
        Matched.expand_read(self)


def build(n, s, f0):
    return (Matched if "24" in n else SharedMatched)(n, s, f0)


def restore(n, s):
    if n in prior:
        return v24.restore(alias(n), s)
    c = checkpoint(path(n, s))
    model = build(n, s, c["f0"])
    model.load_state_dict(c["network"])
    return wrapper(model, c["stats"], c["clock"]).eval()


def flight_codes(d):
    return {f: f"flight_{i:02}" for i, f in enumerate(sorted(d.r.flight.unique()), 1)}


def score(d, n, s):
    y = np.load(pred(n, s))
    assert y.shape == d.y[:, 26:].shape and np.isfinite(y).all()
    tab = d.score(y, n, s)
    e = (y[:, :, 5:7].astype(float) - d.y[:, 26:, 5:7]) ** 2
    rows = []
    for (day, f), ix in d.groups.items():
        z = e[ix].mean(0)
        for k, (a, b) in {**m.bands, **m.leads}.items():
            rows.append([day, f, k, len(ix), *z[a:b].mean(0)])
    return tab.merge(
        pd.DataFrame(rows, columns="date flight band n p2 q2".split()), how="left", validate="1:1"
    )
