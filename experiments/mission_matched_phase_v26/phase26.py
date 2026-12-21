from core26 import *
from train26 import capture
import time


@torch.inference_mode()
def audit(d, s):
    x = raw(d, slice(None), "cpu")
    ref = restore("S24d", s)
    h, t, o = encode(ref, x)
    a = psi(t, o)
    theta = torch.atan2(t[:, :24, 4].double(), t[:, :24, 3].double())
    diff = theta - o[:, :1].double()
    order = torch.arange(1, 5, dtype=torch.double)
    rot = torch.exp(1j * diff[:, :, None] * order)
    oracle = torch.cat([rot.real, rot.imag], 2)
    angle_err = float((a - oracle).abs().max())
    assert angle_err < 5e-6 and a.diff(dim=1).abs().amax((1, 2)).min() > 0
    jumps = (theta.diff(dim=1).abs() > np.pi).any(1)
    assert jumps.any() and (diff.abs() > np.pi).any()
    # Independent complex history, all development windows.
    y = h[:, -16:, [0, 1, 4, 5, 6, 7]].flip(1).double()
    angle = o[:, 1, None, None].double() * 0.04 * np.pi * order[:, None] * torch.arange(16)
    C = torch.exp(1j * angle) @ (y - y.mean(1, keepdim=True)).to(torch.complex128) / 16

    def ascomplex(p):
        r, i = p.double().reshape(len(h), 24, 8, 6).chunk(2, 2)
        return torch.complex(r, i)

    S = ref.net.periodic(h, t, o)
    assert S.equal(S[:, :1].expand_as(S))
    F = restore("F24d", s).net.periodic(h, t, o)
    static = float(abs(ascomplex(S) - C[:, None]).max())
    rotated = float(abs(ascomplex(F) - C[:, None] * rot[..., None]).max())
    inverse = ascomplex(F) * torch.complex(a[:, :, :4].double(), -a[:, :, 4:].double())[..., None]
    recovery = float(abs(inverse - C[:, None]).max())
    assert static < 3e-6 and max(rotated, recovery) < 2e-5
    # Exercise both branch cuts explicitly, including a small nonzero wrapped angle.
    test = t[:2].clone()
    anchor = o[:2].clone()
    anchor[:, 0] = torch.tensor([np.pi - 0.01, -np.pi + 0.01])
    q = -anchor[:, 0]
    test[:, :, 3] = q.cos()[:, None]
    test[:, :, 4] = q.sin()[:, None]
    expected = torch.exp(1j * torch.tensor([0.02, -0.02], dtype=torch.double)[:, None] * order)
    cut = float(abs(psi(test, anchor)[:, 0] - torch.cat([expected.real, expected.imag], 1)).max())
    assert cut < 5e-6
    for n in new:
        r = restore(n, s)
        _, tt, oo = encode(r, x)
        assert torch.equal(psi(tt, oo), a)
        ids = torch.linspace(0, len(h) - 1, 512).long()
        _, inp, _ = capture(r.net, (h[ids], tt[ids], oo[ids]))
        assert inp[:, :, 71:].equal(a[ids])
        assert inp[:, :, :48].equal((S if n.startswith("S") else F)[ids])
    return [
        s,
        len(h),
        int(jumps.sum()),
        int((diff.abs() > np.pi).any(1).sum()),
        angle_err,
        cut,
        static,
        rotated,
        recovery,
        0,
    ]


@torch.inference_mode()
def cost(d, n, s):
    r = restore(n, s)
    x = raw(d, slice(1), "cpu")
    times = []
    for i in range(110):
        start = time.perf_counter_ns()
        physical(r, x)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return [n, s, sum(p.numel() for p in r.net.parameters()), *np.percentile(times[10:], [50, 95])]


d = Data("dev")
if sys.argv[1] == "phase":
    pd.DataFrame(
        [audit(d, s) for s in SEEDS],
        columns="seed windows wraps raw_over_pi psi cut static rotated recovered psi_pair".split(),
    ).to_csv("phase.csv", index=False)
else:
    pd.DataFrame(
        [cost(d, n, s) for s in SEEDS for n in models],
        columns="model seed parameters median_ms p95_ms".split(),
    ).to_csv("cost.csv", index=False)
