from core26 import *
from basis23 import check
import torch.nn.functional as F


# V21 replay_final independent decoder, extended to all eight variants.
@torch.inference_mode()
def independent(ref, x):
    m = ref.net
    h, t, o = encode(ref, x)
    b = m.base(h, t)
    # HistorySkip has no angular or attitude output. Recover the TCN projection
    # by subtracting the analytically reconstructed skip.
    origin = h[:, -1:, :8]
    taps = (h[:, m.base.history_indices] * m.base.mask).flatten(1)
    skip = m.base.readout(
        torch.cat([taps[:, None].expand(-1, 50, -1), taps[:, None] * m.base.lead], 2)
    )
    proj = b - origin - F.pad(skip, (2, 3))
    l = torch.cat([b, proj, t], 2)[:, :24]
    z0 = m.init(h.flatten(1)).tanh()[:, None]
    ir, iz, ih = F.linear(l, m.cell.weight_ih_l0, m.cell.bias_ih_l0).chunk(3, -1)
    hr, hz, hh = F.linear(z0, m.cell.weight_hh_l0, m.cell.bias_hh_l0).chunk(3, -1)
    reset = (ir + hr).sigmoid()
    update = (iz + hz).sigmoid()
    hidden = (1 - update) * (ih + reset * hh).tanh() + update * z0
    feat = torch.cat([h[:, :, :8].reshape(len(h), 1, -1).expand(-1, 24, -1), b[:, :24], hidden], 2)
    if hasattr(m, "B"):
        k = torch.arange(1, 25, dtype=torch.double) / 25
        direct = sum(
            F.linear(feat.double(), w.double(), v.double())
            * (factor * k**i * (1 - k) ** (3 - i))[None, :, None]
            for i, (w, v, factor) in enumerate(zip(m.weight, m.bias, [1, 3, 3, 1]))
        ).float()
    else:
        direct = torch.stack([F.linear(feat[:, j], m.weight[j], m.bias[j]) for j in range(24)], 1)
    y = h[:, 10:, [0, 1, 4, 5, 6, 7]].double().flip(1)
    order = torch.arange(1, 5, dtype=torch.float64)
    angle = o[:, 1:2].double() * 0.04 * np.pi * order
    coef = (
        torch.exp(1j * angle[:, :, None] * torch.arange(16))
        @ (y - y.mean(1, keepdim=True)).to(torch.complex128)
        / 16
    )
    # Advance with a scalar recurrence, not the archived matrix kernel.
    freq = o[:, 1].double()
    phase = torch.zeros_like(freq)
    clock = []
    pole = ref.free[0]
    for j in range(24):
        u = x[2][:, 26 + j - ref.delay, 2].double()
        nxt = pole * freq + (1 - pole) * (ref.bias + ref.gain * u)
        phase = phase + 0.02 * np.pi * (freq + nxt)
        clock.append(phase)
        freq = nxt
    rot = torch.exp(1j * torch.stack(clock, 1)[:, :, None] * order)
    extra = torch.cat([rot.real, rot.imag], 2).float()
    perr = abs(extra - psi(t, o)).max().item()
    assert perr < 2e-5
    if m.mode == "M4":
        rot = torch.ones_like(rot)
    wave = rot[..., None] * coef[:, None]
    pair = torch.cat([wave.real, wave.imag], 2).flatten(2).float()
    delta = 0.0
    if m.mode != "M2":
        inp = m.periodic(h, t, o)
        delta = (pair - inp).abs().max().item()
        if m.mode == "M4":
            assert inp.equal(inp[:, :1].expand_as(inp)) and delta < 3e-6
        assert delta < 2e-5
        direct[:, :, 5:7] += m.read(
            torch.cat([pair, l, extra] if m.read[0].in_features == 79 else [pair, l], 2)
        )
    gate = torch.tensor(
        [1 if i <= 10 else (25 - i) ** 2 * (2 * i - 5) / 3375 for i in range(1, 25)]
    )
    b[:, :24] += gate[None, :, None] * direct
    return b * ref.ys + ref.ym, delta, perr


from train26 import capture, read_check
import time


def verify(d, n, s, f0):
    ck = checkpoint(path(n, s))
    ref = checkpoint(path("W", s))
    assert (ck["step"], ck["seed"], ck["fold"], ck["f0"]) == (8000, s, None, f0)
    assert all(ck[key] == ref[key] for key in ["stats", "clock", "sample_sha"])
    ix = np.arange(len(d.r))
    r = restore(n, s)
    archive = np.load(pred(n, s))
    assert archive.shape == (len(ix), 50, 8)
    x = raw(d, ix[::73], "cpu")
    with torch.no_grad():
        a, coef, perr = independent(r, x)
        b = physical(r, x)
        decoder = float(abs(a - b).max())
        torch.testing.assert_close(a, b, atol=3e-5, rtol=1e-5)
        leak = prefix(r, x)
        delta = tail = 0.0
        for pos in np.array_split(np.arange(len(ix)), int(np.ceil(len(ix) / 256))):
            args = encode(r, raw(d, ix[pos], "cpu"))
            y = r.net(*args)
            base = r.net.base(*args[:2])
            tail = max(tail, float((y[:, 24:] - base[:, 24:]).abs().max()))
            delta = max(delta, float(abs((y * r.ys + r.ym).numpy() - archive[pos]).max()))
        assert tail == 0 and delta < 6e-5
    h, t, o = encode(r, x)
    base, c = r.net.parts(h, t, o)
    w = torch.tensor(ck["stats"]["weights"]).float()
    target = (torch.tensor(d.y[ix[::73], 26:]) - r.ym) / r.ys
    g = r.net.gate
    loss = (
        ((base - target)[:, :24].detach() + g * c).square() * w + g * (1 - g) * c.square() * w
    ).mean()
    params = list(r.net.named_parameters())
    grads = torch.autograd.grad(loss, [p for _, p in params], allow_unused=True)
    assert all((v is None) == k.startswith("base.") for (k, p), v in zip(params, grads))
    assert all(v.isfinite().all() for v in grads if v is not None)
    values = check(r.net, False) if hasattr(r.net, "B") else [None] * 7
    checks = [None] * 5
    if n in new:
        with torch.no_grad():
            _, inp, _ = capture(r.net, (h, t, o))
            assert inp[:, :, 71:].equal(psi(t, o)) and inp[:, :, 48:56].equal(base[:, :24])
            assert inp[:, :, 64:71].equal(t[:, :24])
        checks = read_check(r.net, inp)
    print(n, s, delta, decoder, coef, perr, flush=True)
    return [n, s, len(ix), len(a), delta, tail, leak, decoder, coef, perr, 0, *values, *checks]


if __name__ == "__main__":
    d = Data("dev")
    f0 = Data("train").phase[:, 1].mean(dtype=float)
    for n, s in itertools.product(models, SEEDS):
        if len(sys.argv) > 1 and sys.argv[1] != "queue" and n not in sys.argv[1:]:
            continue
        file = L / f"{n}_{s}.check.csv"
        if file.exists():
            continue
        if "queue" in sys.argv:
            while not pred(n, s).exists():
                time.sleep(2)
        row = verify(d, n, s, f0)
        pd.DataFrame(
            [row],
            columns="model seed windows probe replay tail prefix decoder coeff psi_clock base_grad B unity output offset dx dA db hidden output_H grad_H psi_effect psi_grad".split(),
        ).to_csv(file, index=False)
