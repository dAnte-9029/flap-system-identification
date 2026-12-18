from audit22 import *
import fit21 as fit
from idle import occupied


def debug(s, t, ck):
    f0 = t.phase[:, 1].mean(dtype=float)
    complete = net.Forecast(names["F"], s, f0)
    model = WH("WH", s, f0)
    assert sum(p.numel() for p in model.parameters()) == 63541
    assert all(k.startswith(("base.", "read.")) for k, p in model.named_parameters())
    sha = hashlib.sha256()
    for k, p in model.state_dict().items():
        assert torch.equal(p, complete.state_dict()[k])
        sha.update(k.encode() + p.numpy().tobytes())
    plans, _ = v16.fit.sampling_plan(t.r, s, 8000, False)
    assert (
        hashlib.sha256(b"".join(a[2].astype("<i8").tobytes() for a in plans.values())).hexdigest()
        == ck["sample_sha"]
    )
    ref = wrapper(model, ck["stats"], ck["clock"])
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for ix in plans[32][2][:3]:
        x = raw(t, ix, "cpu")
        h, u, o = encode(ref, x)
        b, c = model.parts(h, u, o)
        torch.testing.assert_close(b, model.base(h, u))
        assert not c[:, :, [0, 1, 2, 3, 4, 7]].count_nonzero()
        e = b - (torch.tensor(t.y[ix, 26:]) - ref.ym) / ref.ys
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
        for group in (model.base, model.read):
            norm = nn.utils.clip_grad_norm_(group.parameters(), 1.0)
            assert norm.isfinite() and norm > 0
        opt.step()
    with torch.no_grad():
        err = prefix(ref, x)
    pd.DataFrame(
        [[s, sha.hexdigest(), ck["sample_sha"], err]], columns=["seed", "init", "sample", "prefix"]
    ).to_csv(L22 / f"debug{s}.csv", index=False)


def train(s, t, d):
    # Scope the V21 trainer to the new member and instrument the two clip calls.
    fit.Forecast = WH
    fit.L = L22
    fit.weight = lambda name, seed, fold: path("WH" if name == "WH" else "W", seed)
    orig = nn.utils.clip_grad_norm_
    save = fit.atomic
    resume = L22 / f"WH_{s}.resume"
    counts = torch.zeros(2, 2, device="cuda", dtype=torch.long)
    if resume.exists():
        counts.copy_(checkpoint(resume)["clips"])

    def clip(group, limit):
        norm = orig(group, limit)
        i = int(len(group) == 4)
        counts[i, 0].add_(1)
        counts[i, 1].add_(norm > limit)
        return norm

    def atomic(file, obj):
        save(file, dict(**obj, clips=counts.cpu()))

    try:
        fit.atomic = atomic
        nn.utils.clip_grad_norm_ = clip
        fit.run(t, d, "WH", s, None)
    finally:
        nn.utils.clip_grad_norm_ = orig
        fit.atomic = save
    c = checkpoint(path("WH", s))["clips"]
    assert (c[:, 0] == 8000).all()
    print(s, c)


if __name__ == "__main__":
    if occupied():
        raise SystemExit(75)
    net.gpu()
    t = Data("train")
    if sys.argv[1] == "debug":
        for s in SEEDS:
            debug(s, t, checkpoint(path("W", s)))
        pd.concat([pd.read_csv(L22 / f"debug{s}.csv") for s in SEEDS]).to_csv(
            "initial.csv", index=False
        )
    else:
        assert list(pd.read_csv("initial.csv").seed) == list(SEEDS)
        d = Data("dev")
        for s in SEEDS[int(net.device) :: 2]:
            train(s, t, d)
