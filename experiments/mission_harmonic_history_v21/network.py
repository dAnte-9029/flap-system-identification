import os, subprocess
from mission21 import *
import torch
from torch import nn

device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(ROOT.parent / "mission_final_v20"))
from final_model import build_arm, v16
from verify_models import wrapper, checkpoint

os.environ["CUDA_VISIBLE_DEVICES"] = device
torch.set_num_threads(1)


def gpu():
    assert device in ("0", "1")
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    assert torch.cuda.device_count() == 1 and str(
        torch.cuda.get_device_properties(0).uuid
    ).lower().removeprefix("gpu-") == uuid.lower().removeprefix("gpu-")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    print(device, uuid, flush=True)


def weight(name, s, f=None):
    suffix = str(s) + ("" if f is None else f"_fold{f}")
    if name == "B0" and (s == 17 or f is None):
        return OLD / "mission_nearfield_v19/weights" / f"joint_direct_{suffix}.pt"
    if name in ("B0", "B1"):
        return V20 / "weights" / f'{"wide" if name=="B1" else "Full"}_{suffix}.pt'
    return L / f"{name}_{suffix}.pt"


def raw(d, ids, dev):
    return [torch.as_tensor(x[ids], device=dev) for x in (d.y[:, :26], d.head, d.u, d.phase)]


def encode(ref, x):
    h, t = ref.encode_inputs(*x, None)
    return h, t, x[-1]


class Forecast(nn.Module):
    """Wide A+C and a direct local decoder. T3 detaches features and the trainer detaches targets."""

    def __init__(self, name, seed, f0):
        super().__init__()
        self.base = build_arm("wide", seed)
        self.arm, self.strategy = name.split("_")
        self.regularized = self.arm.startswith(("M13", "M14"))
        self.steps = 24 if self.arm.startswith("M14") else 15
        self.mode = self.arm if not self.regularized else self.arm[3:] or "M5"
        self.init = nn.Linear(338, 32)
        self.cell = nn.GRU(23, 32, batch_first=True)
        self.weight = nn.Parameter(torch.zeros(self.steps, 8, 248))
        self.bias = nn.Parameter(torch.zeros(self.steps, 8))
        gate = 1 - w[:15]
        if self.steps == 24:
            z = np.clip((np.arange(1, 25) * 20 - 200) / 300, 0, 1)
            gate = (1 - 3 * z * z + 2 * z**3).astype("f4")
        self.register_buffer("gate", torch.tensor(gate)[None, :, None])
        self.register_buffer("f0", torch.tensor(float(f0)))
        self.n = 24 if self.arm == "M12L" else 16
        self.order = 2 if self.arm == "M12H" else 4
        self.register_buffer("lags", torch.arange(self.n).float())
        self.register_buffer("harm", torch.arange(1, self.order + 1).float())
        self.register_buffer("k", torch.arange(1, self.steps + 1).float())
        if self.mode != "M2":
            self.read = nn.Sequential(nn.Linear(12 * self.order + 23, 32), nn.Tanh(), nn.Linear(32, 2))
            nn.init.zeros_(self.read[-1].weight)
            nn.init.zeros_(self.read[-1].bias)
            if self.arm == "M11":
                self.speed = nn.Parameter(torch.ones(()))

    def periodic(self, h, t, o):
        """Rotate lag-indexed cosine/sine coefficients using only the origin and causal tape."""
        x = h[:, -self.n :].flip(1)
        x = torch.cat([x[:, :, :2], x[:, :, 4:]], 2)[:, :, :6]
        x = x - x.mean(1, keepdim=True)
        if self.mode == "M7":
            return x.reshape(-1, 8, 2, 6).mean(2).flatten(1)[:, None].expand(-1, self.steps, -1)
        f = o[:, 1] if self.mode not in ("M3", "FixedRead") else self.f0.expand(len(h))
        nu = 0.04 * np.pi * f[:, None] * self.harm
        angle = nu[:, :, None] * self.lags
        a, b = (torch.cat([angle.cos(), angle.sin()], 1) @ x / self.n).chunk(2, 1)
        speed = getattr(
            self, "speed", {"M3": 0, "M4": 0, "M6": -1, "M8": 0.5, "M9": 2}.get(self.mode, 1)
        )
        advance = 0.04 * np.pi * self.f0 * self.harm[None] if self.mode == "FixedDelta" else nu
        delta = advance[:, None] * self.k[None, :, None] * speed
        if self.mode in ("M10", "Reverse", "FixedRead"):
            delta = (torch.atan2(t[:, : self.steps, 4], t[:, : self.steps, 3]) - o[:, :1])[
                :, :, None
            ] * self.harm
            if self.mode == "Reverse":
                delta = -delta
        co, si = delta.cos()[..., None], delta.sin()[..., None]
        return torch.cat(
            [a[:, None] * co - b[:, None] * si, a[:, None] * si + b[:, None] * co], 2
        ).flatten(2)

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
            (h.index_select(1, base.history_indices) * base.mask).flatten(1)[:, None].expand(-1, 50, -1)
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
        c = torch.einsum("bkd,kod->bko", inputs, self.weight) + self.bias
        if self.mode != "M2":
            pq = self.read(torch.cat([self.periodic(h, t, o), local], 2))
            c = c + nn.functional.pad(pq, (5, 1))
        return b, c

    def forward(self, h, t, o):
        b, c = self.parts(h, t, o)
        return torch.cat([b[:, : self.steps] + self.gate * c, b[:, self.steps :]], 1)


def restore(name, s, f=None, dev="cpu"):
    ck = checkpoint(weight(name, s, f))
    assert (ck["step"], ck["seed"], ck["fold"]) == (8000, s, f)
    net = (
        build_arm({"B0": "Full", "B1": "wide"}[name], s)
        if name in ("B0", "B1")
        else Forecast(name, s, ck["f0"])
    )
    net.load_state_dict(ck["network"])
    return wrapper(net, ck["stats"], ck["clock"]).to(dev).eval()


def physical(ref, x):
    if isinstance(ref.net, Forecast):
        return ref.net(*encode(ref, x)) * ref.ys + ref.ym
    return ref(*x, None)


class MissionPredictor(nn.Module):
    """Physical-unit interface for a single frozen V21 member."""

    def __init__(self, seed=17, arm="M14M10_T3", fold=None):
        super().__init__()
        self.ref = restore(arm, seed, fold)
        self.eval()

    def forward(self, motion, heading, reference, origin):
        """B×26×8, B×26×2, B×76×3, B×2 -> B×50×8. Reference includes 26 past intervals."""
        return physical(self.ref, [motion, heading, reference, origin])
