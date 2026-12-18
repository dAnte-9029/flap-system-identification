from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
L = HERE / "local"
L.mkdir(exist_ok=True)
V22 = HERE.parent / "mission_history_audit_v22"
sys.path.insert(0, str(V22))
import audit22 as old
from audit22 import (
    Data,
    torch,
    nn,
    np,
    pd,
    net,
    m,
    v16,
    raw,
    encode,
    physical,
    wrapper,
    checkpoint,
    digest,
    SEEDS,
    prefix,
    boot,
)

old.L22 = old.trees / "mission-history-audit-v22/experiments" / V22.name / "local"
templates = {"WD4": "WD", "F4": "F"}
prior = ["W", "WH", "WD", "F"]
models = prior + list(templates)


def path(n, s):
    return L / f"{n}_{s}.pt" if n in templates else old.path(n, s)


def pred(n, s):
    return path(n, s).with_suffix(".npy") if n in templates else old.pred(n, s)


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


class Shared(net.Forecast):
    def __init__(self, name, seed, f0):
        super().__init__(old.names[templates[name]], seed, f0)
        self.weight = nn.Parameter(torch.zeros(4, 8, 248))
        self.bias = nn.Parameter(torch.zeros(4, 8))
        s = torch.arange(1, 25, dtype=torch.float64) / 25
        self.register_buffer(
            "B",
            torch.stack(
                [(1 - s) ** 3, 3 * s * (1 - s) ** 2, 3 * s * s * (1 - s), s**3], 1
            ).float(),
        )

    def affine(self, x):
        w = (self.B @ self.weight.flatten(1)).view(24, 8, 248)
        return torch.einsum("bkd,kod->bko", x, w) + self.B @ self.bias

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
            pq = self.read(torch.cat([self.periodic(h, t, o), local], 2))
            c = c + nn.functional.pad(pq, (5, 1))
        return b, c


def restore(n, s):
    if n in prior:
        return old.restore(n, s)
    ck = checkpoint(path(n, s))
    model = Shared(n, s, ck["f0"])
    model.load_state_dict(ck["network"])
    return wrapper(model, ck["stats"], ck["clock"]).eval()
