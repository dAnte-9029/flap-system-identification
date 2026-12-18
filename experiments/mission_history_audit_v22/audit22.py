import os, sys, hashlib
from pathlib import Path

A = Path(__file__).resolve().parent
L22 = A / "local"
L22.mkdir(exist_ok=True)
trees = A.parents[2]
V = A.parent / "mission_harmonic_history_v21"
archive = trees / "mission-harmonic-history-v21/experiments" / V.name / "local"
os.environ["MISSION_V9_CACHE"] = str(
    trees / "mission-cross-date-v9/experiments/mission_cross_date/.cache"
)
sys.path.insert(0, str(V))
import network as net, mission21 as m
from network import torch, nn, np, pd, Data, SEEDS, raw, encode, physical, checkpoint, wrapper, v16
from scores import boot

net.L = m.L = archive
assert net.V20 == trees / "mission-model-finalization-v20/experiments/mission_final_v20"
assert v16.GRID_CACHE == Path(os.environ["MISSION_V9_CACHE"])
names = dict(W="B1", WD="M14M2_T3", F="M14M10_T3", S="M14M4_T3", C="M14_T3", WH="WH")


def path(n, s):
    return L22 / f"WH_{s}.pt" if n == "WH" else net.weight(names[n], s)


def pred(n, s):
    p = path(n, s)
    if n == "W":
        p = p.parents[1] / "predictions" / p.name
    return p.with_suffix(".npy")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class WH(net.Forecast):
    def __init__(self, name, s, f0):
        super().__init__(names["F"], s, f0)
        del self.init, self.cell, self.weight, self.bias

    def parts(self, h, t, o):
        # Preserve V21 arithmetic order, including the separate projection tap.
        base = self.base
        core = base.base
        origin = h[:, -1, :8]
        ctx = torch.cat([origin, core.enc(h)[1][0]], 1)
        tok = core.project(
            torch.cat([ctx[:, None].expand(-1, 50, -1), t[:, :, :3]], 2)
        ) + core.phase(t[:, :, 3:])
        proj = core.output(core.layers(tok.transpose(1, 2)).transpose(1, 2))
        r = origin[:, None] + proj
        taps = (
            (h.index_select(1, base.history_indices) * base.mask)
            .flatten(1)[:, None]
            .expand(-1, 50, -1)
        )
        skip = base.readout(torch.cat([taps, taps * base.lead], 2))
        b = torch.cat([r[:, :, :2], r[:, :, 2:5] + skip, r[:, :, 5:]], 2)
        local = torch.cat([b[:, :24], proj[:, :24], t[:, :24]], 2).detach()
        pq = self.read(torch.cat([self.periodic(h, t, o), local], 2))
        return b, nn.functional.pad(pq, (5, 1))


def restore(n, s):
    if n != "WH":
        return net.restore(names[n], s)
    ck = checkpoint(path(n, s))
    model = WH(n, s, ck["f0"])
    model.load_state_dict(ck["network"])
    return wrapper(model, ck["stats"], ck["clock"]).eval()


def prefix(ref, x):
    j = torch.arange(50)
    z = [a[:1].expand(50, *a.shape[1:]).contiguous() for a in x]
    y = physical(ref, z)
    z[2][:, 26:] += (j[:, None] < j)[..., None] * 0.2
    err = (physical(ref, z) - y).abs()[j[:, None] >= j].max().item()
    assert err < 1e-6
    return err
