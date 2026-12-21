from core25 import *
from idle import occupied
import fit21 as fit


def debug(t):
    rows = []
    for (f, s), items in itertools.groupby(jobs, key=lambda z: z[:2]):
        ii = np.flatnonzero(t.r.fold != f)
        ck = checkpoint(path("B1", s, f))
        f0 = t.phase[ii, 1].mean(dtype=float)
        plans, _ = v16.fit.sampling_plan(t.r.iloc[ii], s, 8000, False)
        sha = hashlib.sha256(
            b"".join(a[2].astype("<i8").tobytes() for a in plans.values())
        ).hexdigest()
        assert sha == ck["sample_sha"]
        hashes = {}
        for _, _, n in items:
            model = build(n, s, f0)
            orig = net.Forecast(prior[dict(WD4="WD", S4="S24", F4="F")[n]], s, f0)
            assert model.strategy == "T3" and model.mode == orig.mode
            assert model.weight.shape == (4, 8, 248) and model.bias.shape == (4, 8)
            assert not model.weight.count_nonzero() and not model.bias.count_nonzero()
            hsh = hashlib.sha256()
            for k, p in model.state_dict().items():
                if k not in ("weight", "bias", "B"):
                    assert torch.equal(p, orig.state_dict()[k])
                hsh.update(k.encode() + p.numpy().tobytes())
            hashes[n] = hsh.hexdigest()
            count = sum(p.numel() for p in model.parameters())
            assert count == (85459 if n == "WD4" else 87829)
            steps = 3 if (f, s) == (0, 17) else 0
            rows.append([f, s, n, count, sha, hashes[n], steps])
            if not steps:
                continue
            r = wrapper(model, ck["stats"], ck["clock"])
            opt = torch.optim.Adam(model.parameters(), lr=0.001)
            for ix in ii[plans[32][2][:steps]]:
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
        assert hashes["S4"] == hashes["F4"]
    pd.DataFrame(
        rows, columns="fold seed model parameters sampler init debug_steps".split()
    ).to_csv("initial.csv", index=False)


def run(n, s, f, t):
    target = path(n, s, f)
    if target.exists():
        assert pred(n, s, f).exists() and checkpoint(target)["step"] == 8000
        return
    fit.Forecast = build
    fit.L = L
    fit.weight = path
    original = nn.utils.clip_grad_norm_
    save = fit.atomic
    resume = target.with_suffix(".resume")
    start = checkpoint(resume)["step"] if resume.exists() else 0
    print("start", target.stem, "resume", start, flush=True)
    norms = torch.zeros(2, 8000, device="cuda")
    index = torch.zeros(2, 1, dtype=torch.long, device="cuda")
    if resume.exists():
        state = checkpoint(resume)
        norms.copy_(state["norms"])
        index.fill_(state["step"])

    # fit21 calls W then local once per captured update. The index advances on replay.
    def clip(group, limit):
        value = original(group, limit)
        j = int(group[0].shape == (4, 8, 248))
        norms[j].scatter_(0, index[j], value.reshape(1))
        index[j].add_(1)
        return value

    def atomic(file, obj):
        assert (index == obj["step"]).all()
        save(file, dict(**obj, norms=norms.cpu(), resumed=start))

    try:
        fit.atomic = atomic
        nn.utils.clip_grad_norm_ = clip
        fit.run(t, t, n, s, f)
    finally:
        fit.atomic = save
        nn.utils.clip_grad_norm_ = original
    g = checkpoint(target)["norms"].numpy()
    assert np.isfinite(g).all() and (g > 0).all()
    print(n, s, (g > 1).sum(1), flush=True)


if __name__ == "__main__":
    if occupied():
        raise SystemExit(75)
    net.gpu()
    assert len(pd.read_csv("alignment.csv")) == 3
    t = Data("train")
    if sys.argv[1] == "debug":
        debug(t)
    else:
        assert len(pd.read_csv("initial.csv")) == 27
        for i, (f, s, n) in enumerate(jobs):
            if i % 2 == int(net.device):
                run(n, s, f, t)
