from core26 import *
from idle import occupied
import fit21 as fit


def capture(model, args):
    values = []
    hook = model.read.register_forward_hook(lambda mod, x, y: values.extend([x[0], y]))
    try:
        y = model(*args)
    finally:
        hook.remove()
    return y, *values


def read_check(model, x):
    # Separate the two column blocks and use float64 for the independent path.
    a, b = model.read[0], model.read[2]
    x = x.detach().requires_grad_()
    h = model.read[:2](x)
    y = b(h)
    u = (
        x[:, :, :71].double() @ a.weight[:, :71].double().T
        + x[:, :, 71:].double() @ a.weight[:, 71:].double().T
        + a.bias.double()
    ).tanh()
    z = u @ b.weight.double().T + b.bias.double()
    v = torch.linspace(-1, 1, y.numel()).reshape_as(y) / len(x)
    pars = [x, *model.read.parameters()]
    g = torch.autograd.grad(y, pars, v)
    g2 = torch.autograd.grad(z, pars, v.double())
    diff = [
        float((h - u).abs().max().detach()),
        float((y - z).abs().max().detach()),
        max(float((l - r).abs().max()) for l, r in zip(g, g2)),
    ]
    assert max(diff) < 3e-5
    effect = float((y - model.read(nn.functional.pad(x[:, :, :71], (0, 8)))).abs().max().detach())
    grad = float(g[1][:, 71:].abs().max())
    assert effect > 0 and grad > 0
    return [*diff, effect, grad]


def debug():
    t = Data("train")
    f0 = t.phase[:, 1].mean(dtype=float)
    rows = []
    for s in SEEDS:
        ck = checkpoint(path("W", s))
        plans, _ = v16.fit.sampling_plan(t.r, s, 8000, False)
        sha = hashlib.sha256(
            b"".join(a[2].astype("<i8").tobytes() for a in plans.values())
        ).hexdigest()
        assert sha == ck["sample_sha"]
        initial = {}
        features = {}
        for n in new:
            ref = template(n[:-1], s, f0)
            rng = torch.get_rng_state()
            model = build(n, s, f0)
            assert torch.equal(rng, torch.get_rng_state())
            assert model.mode == ref.mode and model.strategy == "T3"
            assert sha == checkpoint(path(n[:-1], s))["sample_sha"]
            hsh = hashlib.sha256()
            for k, p in model.state_dict().items():
                q = ref.state_dict()[k]
                if k == "read.0.weight":
                    q = nn.functional.pad(q, (0, 8))
                assert torch.equal(p, q)
                hsh.update(k.encode() + p.numpy().tobytes())
            tag = n[1:]
            assert initial.setdefault(tag, hsh.hexdigest()) == hsh.hexdigest()
            count = sum(p.numel() for p in model.parameters())
            assert count == (127925 if tag == "24d" else 88085)
            assert sum(p.numel() for p in model.read.parameters()) == 2626
            r = wrapper(model, ck["stats"], ck["clock"])
            with torch.no_grad():
                args = encode(r, raw(t, plans[32][2][0], "cpu"))
                y, x, _ = capture(model, args)
                z, u, _ = capture(ref, args)
                assert x[:, :, :71].equal(u) and x[:, :, 71:].equal(psi(args[1], args[2]))
                assert features.setdefault(tag, x[:, :, 71:]).equal(x[:, :, 71:])
                hid = (model.read[:2](x) - ref.read[:2](u)).abs().max().item()
                forward = (y - z).abs().max().item()
                assert max(hid, forward) < 3e-5
            import copy

            probe = copy.deepcopy(model)
            with torch.no_grad():
                for p in probe.read.parameters():
                    p.normal_(std=0.1)
            checks = read_check(probe, x)
            opt = torch.optim.Adam(model.parameters(), lr=0.001)
            assert any(p is model.read[0].weight for p in opt.param_groups[0]["params"])
            for ix in plans[32][2][:3]:
                x = raw(t, ix, "cpu")
                b, c = model.parts(*encode(r, x))
                e = b - (torch.tensor(t.y[ix, 26:]) - r.ym) / r.ys
                w = torch.tensor(ck["stats"]["weights"]).float()
                g = model.gate
                z = e[:, :24].detach()
                local = ((z + g * c).square() * w).mean() + (g * (1 - g) * c.square() * w).mean()
                torch.testing.assert_close(
                    local, (((1 - g) * z.square() + g * (z + c).square()) * w).mean()
                )
                assert all(
                    v is None
                    for v in torch.autograd.grad(
                        local, model.base.parameters(), allow_unused=True, retain_graph=True
                    )
                )
                opt.zero_grad()
                (local + (e.square() * w).mean()).backward()
                assert all(
                    p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
                )
                for flag in [True, False]:
                    group = [
                        p for k, p in model.named_parameters() if k.startswith("base.") == flag
                    ]
                    assert nn.utils.clip_grad_norm_(group, 1.0) > 0
                opt.step()
            with torch.no_grad():
                err = prefix(r, x)
            assert model.read[0].weight[:, 71:].count_nonzero()
            rows.append([n, s, count, sha, hsh.hexdigest(), hid, forward, err, *checks])
    pd.DataFrame(
        rows,
        columns="model seed parameters sampler init zero_hidden zero_forward prefix hidden output grad psi_effect psi_grad".split(),
    ).to_csv("initial.csv", index=False)


def run(n, s, t, d):
    fit.Forecast = build
    fit.L = L
    fit.weight = lambda arm, seed, fold: path("W" if arm == "B1" else arm, seed)
    original = nn.utils.clip_grad_norm_
    save = fit.atomic
    resume = L / f"{n}_{s}.resume"
    norms = torch.zeros(3, 8000, device="cuda")
    index = torch.zeros(2, 1, dtype=torch.long, device="cuda")
    if resume.exists():
        state = checkpoint(resume)
        norms.copy_(state["norms"])
        index.fill_(state["step"])

    start = int(index[0, 0])
    print(n, s, "resume", start, flush=True)

    # fit21 calls W then local once per captured update. The index advances on replay.
    def clip(group, limit):
        j = int(tuple(group[0].shape) in [(4, 8, 248), (24, 8, 248)])
        if j:
            w = next(p for p in group if p.shape == (32, 79))
            norms[2].scatter_(0, index[j], w.grad[:, 71:].norm().reshape(1))
        value = original(group, limit)
        norms[j].scatter_(0, index[j], value.reshape(1))
        index[j].add_(1)
        return value

    def atomic(file, obj):
        assert (index == obj["step"]).all()
        save(file, dict(**obj, norms=norms.cpu(), resumed=start))

    try:
        fit.atomic = atomic
        nn.utils.clip_grad_norm_ = clip
        fit.run(t, d, n, s, None)
    finally:
        fit.atomic = save
        nn.utils.clip_grad_norm_ = original
    g = checkpoint(path(n, s))["norms"].numpy()
    assert np.isfinite(g).all() and (g[:2] > 0).all() and g[2, 1:].max() > 0
    print(n, s, (g > 1).sum(1), flush=True)


if __name__ == "__main__":
    if occupied():
        raise SystemExit(75)
    net.gpu()
    assert len(pd.read_csv("alignment.csv")) == 6
    if sys.argv[1] == "debug":
        debug()
    else:
        assert len(pd.read_csv("initial.csv")) == 12
        t, d = Data("train"), Data("dev")
        for i, (s, n) in enumerate(jobs):
            if i % 2 == int(net.device):
                assert not path(n, s).exists() or pred(n, s).exists()
                run(n, s, t, d)
