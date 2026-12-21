from boundary import *


@torch.no_grad()
def check(s):
    d = Data("dev")
    ref = restore("W", s)
    x = raw(d, np.arange(50), "cpu")
    h, t, o = encode(ref, x)
    j = torch.arange(50)
    changed = [a.clone() for a in x]
    changed[2][:, 26:] += (j[:, None] < j)[..., None] * 0.31
    rows = []
    for mode in prefixes + pads:
        z = ref.net.base.layers
        hooks = []
        if mode in prefixes[1:]:
            m = int(mode[-1])

            def prepend(module, args):
                u = args[0]
                return F.pad(u, (m, 0), mode="replicate" if mode.startswith("copy") else "constant")

            hooks = [
                z.register_forward_pre_hook(prepend),
                z.register_forward_hook(lambda mod, args, y: y[:, :, -50:]),
            ]
        for layer in z:
            if mode in ("allpad", f"d{layer.pad//2}"):

                def replace(module, args):
                    u = args[0].clone()
                    i = 2 * module.dilation[0]
                    u[:, :, :i] = u[:, :, i : i + 1]
                    return u

                hooks.append(layer.conv.register_forward_pre_hook(replace))
        try:
            expected = ref.net(h, t)
        finally:
            for hook in hooks:
                hook.remove()
        actual = forward(ref.net, h, t, mode)[0]
        other = forward(ref.net, *encode(ref, changed)[:2], mode)[0]
        err = float(abs(actual - expected).max())
        leak = float(abs((other - actual) * ref.ys)[j[:, None] >= j].max())
        assert err < 1e-6 and leak < 1e-6
        rows.append([s, mode, err, leak])
    return rows


def static(s):
    d = Data("dev")
    r = restore("S4", s)
    model = r.net
    ck = checkpoint(path("S4", s))
    ref = checkpoint(path("F4", s))
    assert all(ck[k] == ref[k] for k in ("stats", "clock", "sample_sha", "f0"))
    h, t, o = encode(r, raw(d, np.linspace(0, len(d.r) - 1, 256, dtype=int), "cpu"))
    x = h[:, -16:, [0, 1, 4, 5, 6, 7]].flip(1).double()
    angle = (
        o[:, 1, None, None].double()
        * torch.arange(1, 5)[None, :, None]
        * torch.arange(16)[None, None, :]
        * (np.pi * 0.04)
    )
    z = torch.exp(1j * angle) @ (x - x.mean(1, keepdim=True)).to(torch.complex128) / 16
    coeff = torch.cat([z.real, z.imag], 1).flatten(1)[:, None].expand(-1, 24, -1)
    a = model.periodic(h, t, o)
    delta = float((a - coeff).abs().max())
    assert a.equal(a[:, :1].expand_as(a)) and delta < 2e-5
    # Recover the unrotated F4 coefficients by giving its H rotation zero phase difference.
    f4 = restore("F4", s).net
    anchor = o.clone()
    anchor[:, 0] = 0
    tape = t.clone()
    tape[:, :, 3:5] = torch.tensor([1.0, 0.0])
    assert f4.periodic(h, tape, anchor).equal(a)
    seen = []
    hook = model.read.register_forward_pre_hook(lambda mod, args: seen.append(args[0]))
    b, c = model.parts(h, t, o)
    hook.remove()
    local = seen[0][:, :, 48:]
    assert torch.equal(local[:, :, 16:], t[:, :24])
    H = model.read(torch.cat([coeff.float(), local], 2))
    start = model.init(h.flatten(1)).tanh()[None]
    state = torch.stack([model.cell(local[:, k : k + 1], start)[0][:, 0] for k in range(24)], 1)
    inputs = torch.cat([h[:, :, :8].flatten(1)[:, None].expand(-1, 24, -1), b[:, :24], state], 2)
    k = torch.arange(1, 25, dtype=torch.double) / 25
    D = sum(
        F.linear(inputs.double(), w.double(), v.double())
        * (factor * k**i * (1 - k) ** (3 - i))[None, :, None]
        for i, (w, v, factor) in enumerate(zip(model.weight, model.bias, [1, 3, 3, 1]))
    )
    y = b.double().clone()
    y[:, :24] += model.gate * (D + F.pad(H, (5, 1)))
    err = float(((y - model(h, t, o)) * r.ys).abs().max().detach())
    assert err < 6e-5
    grad = torch.autograd.grad(
        (
            (b[:, :24].detach() + model.gate * c).square() * torch.tensor(ck["stats"]["weights"])
        ).mean(),
        model.base.parameters(),
        allow_unused=True,
    )
    assert all(g is None for g in grad)
    return [s, delta, err, float(H.diff(dim=1).abs().max().detach()), 0]


pd.DataFrame(
    [row for s in SEEDS for row in check(s)], columns="seed mode index future".split()
).to_csv("prefix.csv", index=False)
pd.DataFrame(
    [static(s) for s in SEEDS], columns="seed coeff physical H_change base_grad".split()
).to_csv("static.csv", index=False)
