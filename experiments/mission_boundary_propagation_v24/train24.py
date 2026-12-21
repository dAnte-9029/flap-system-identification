from core24 import *
from idle import occupied
import fit21 as fit


def debug():
    t = Data("train")
    rows = []
    for s in SEEDS:
        ck = checkpoint(path("W", s))
        f0 = t.phase[:, 1].mean(dtype=float)
        plans, _ = v16.fit.sampling_plan(t.r, s, 8000, False)
        sha = old.hashlib.sha256(
            b"".join(a[2].astype("<i8").tobytes() for a in plans.values())
        ).hexdigest()
        assert sha == ck["sample_sha"]
        for n in templates:
            orig = prev.Shared("F4", s, f0)
            model = Shared(n, s, f0)
            assert model.weight.shape == (4, 8, 248) and model.bias.shape == (4, 8)
            assert not model.weight.count_nonzero() and not model.bias.count_nonzero()
            hsh = old.hashlib.sha256()
            for k, p in model.state_dict().items():
                assert torch.equal(p, orig.state_dict()[k])
                hsh.update(k.encode() + p.numpy().tobytes())
            count = sum(p.numel() for p in model.parameters() if p.requires_grad)
            assert count == dict(S4=87829)[n]
            r = wrapper(model, ck["stats"], ck["clock"])
            opt = torch.optim.Adam(model.parameters(), lr=0.001)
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
            match = pd.read_csv(V23 / "initial.csv").query("model=='F4' and seed==@s").iloc[0]
            assert (sha, hsh.hexdigest()) == (match.sampler, match.init)
            rows.append([s, n, count, sha, hsh.hexdigest(), err])
    pd.DataFrame(rows, columns="seed model parameters sampler init prefix".split()).to_csv(
        "initial.csv", index=False
    )


def run(n, s, t, d):
    fit.Forecast = Shared
    fit.L = L
    fit.weight = lambda arm, seed, fold: path("W" if arm == "B1" else arm, seed)
    original = nn.utils.clip_grad_norm_
    save = fit.atomic
    resume = L / f"{n}_{s}.resume"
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
        save(file, dict(**obj, norms=norms.cpu()))

    try:
        fit.atomic = atomic
        nn.utils.clip_grad_norm_ = clip
        fit.run(t, d, n, s, None)
    finally:
        fit.atomic = save
        nn.utils.clip_grad_norm_ = original
    g = checkpoint(path(n, s))["norms"].numpy()
    assert np.isfinite(g).all() and (g > 0).all()
    print(n, s, (g > 1).sum(1), flush=True)


if __name__ == "__main__":
    if occupied():
        raise SystemExit(75)
    net.gpu()
    if sys.argv[1] == "debug":
        debug()
    else:
        assert len(pd.read_csv("initial.csv")) == 3
        t, d = Data("train"), Data("dev")
        for s in SEEDS:
            if list(SEEDS).index(s) % 2 == int(net.device):
                assert not path("S4", s).exists() or pred("S4", s).exists()
                run("S4", s, t, d)
