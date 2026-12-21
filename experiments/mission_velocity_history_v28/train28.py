from model28 import *
from idle import occupied
import fit21 as fit


@torch.no_grad()
def wiring(model, ref, args):
    h = args[0]
    y = ref(*args)
    assert model(*args).equal(y)
    model.velocity.normal_(std=0.03)
    assert model.history(torch.zeros_like(h)).count_nonzero() == 0
    x = torch.cat([h[:, j, :8] for j in range(24)], 1).double()
    w = model.velocity.double()
    if len(w) == 4:
        basis = prev.prev.Shared("F4", 17, 1.).B
        assert basis.equal(model.basis)
        w = (basis.double() @ w.flatten(1)).view(24, 3, 192)
    v = torch.einsum("bi,koi->bko", x, w)
    b, c = model.parts(*args)
    assert b.equal(ref.parts(*args)[0])
    out = model(*args)
    assert out[:, :, [0,1,5,6,7]].equal(y[:, :, [0,1,5,6,7]])
    assert out[:, 24:].equal(b[:, 24:])
    delta = max((c[:, :, 2:5] - v).abs().max().item(),
                (out[:, :24, 2:5] - y[:, :24, 2:5] - model.gate*v).abs().max().item())
    assert delta < 2e-6
    model.velocity.zero_()
    return delta


def debug(t, d):
    assert Path(fit.__file__).parent == m.ROOT
    assert set(t.r.date).isdisjoint(d.r.date)
    for data in (t, d):
        keys = data.r[["key", "idx", "t_us", "date", "flight"]]
        assert not keys.duplicated(["key", "idx"]).any()
        sha = hashlib.sha256(keys.to_csv(index=False).encode()).hexdigest()
        assert data.split + "_ordered_keys," + sha in Path("program.md").read_text()
    rows = []
    f0 = t.phase[:, 1].mean(dtype=float)
    for s in SEEDS:
        ck = checkpoint(path("W", s))
        plans, _ = v16.fit.sampling_plan(t.r, s, 8000, False)
        sha = hashlib.sha256(
            b"".join(a[2].astype("<i8").tobytes() for a in plans.values())
        ).hexdigest()
        assert sha == ck["sample_sha"]
        for n, arm in zip(prior, ["M14M10_T3", "F4", "D27B"]):
            c = checkpoint(path(n, s))
            assert (c["arm"], c["seed"], c["step"], c["fold"]) == (arm, s, 8000, None)
            assert all(c[k] == ck[k] for k in ["stats", "sample_sha", "clock"])
        orig = prev.Candidate("D27B", s, f0)
        for n in sizes:
            model = Candidate(n, s, f0)
            assert model.weight.shape == (24, 8, 56) and model.bias.shape == (24, 8)
            assert not model.weight.count_nonzero() and not model.bias.count_nonzero()
            assert (
                model.read[0].in_features == 71
                and sum(p.numel() for p in model.read.parameters()) == 2370
            )
            count = sum(p.numel() for p in model.parameters())
            assert count == counts[n]
            for k, p in model.state_dict().items():
                if k not in ("velocity", "basis"):
                    assert p.equal(orig.state_dict()[k])
            r = wrapper(model, ck["stats"], ck["clock"])
            delta = wiring(model, orig, encode(r, raw(t, plans[32][2][0], "cpu")))
            opt = torch.optim.Adam(model.parameters(), lr=0.001)
            for ix in plans[32][2][:3]:
                x = raw(t, ix, "cpu")
                b, c = model.parts(*encode(r, x))
                e = b - (torch.tensor(t.y[ix, 26:]) - r.ym) / r.ys
                g = model.gate
                w = torch.tensor(ck["stats"]["weights"]).float()
                loss = (
                    ((e[:, :24].detach() + g * c).square() + g * (1 - g) * c.square()) * w
                ).mean()
                assert all(
                    a is None
                    for a in torch.autograd.grad(
                        loss, model.base.parameters(), allow_unused=True, retain_graph=True
                    )
                )
                opt.zero_grad()
                (loss + (e.square() * w).mean()).backward()
                for base in (True, False):
                    group = [
                        p for k, p in model.named_parameters() if k.startswith("base.") == base
                    ]
                    assert all(p.grad is not None for p in group)
                    assert nn.utils.clip_grad_norm_(group, 1.0, error_if_nonfinite=True) > 0
                assert model.velocity.grad.norm() > 0
                opt.step()
            rows.append([n, s, count, sha, 3, delta])
    pd.DataFrame(rows, columns="model seed parameters sampler debug_steps wiring".split()).to_csv(
        "initial.csv", index=False
    )


if __name__ == "__main__":
    if occupied():
        raise SystemExit(75)
    net.gpu()
    t, d = Data("train"), Data("dev")
    if sys.argv[1] == "debug":
        debug(t, d)
    else:
        assert len(pd.read_csv("initial.csv")) == len(sizes) * len(SEEDS)
        fit.Forecast = Candidate
        fit.L = L
        fit.weight = lambda n, s, f: path("W" if n == "B1" else n, s)
        for i, s in enumerate(SEEDS):
            if i % 2 != int(net.device):
                continue
            for n in sizes:
                p = path(n, s)
                if p.exists() and not p.with_suffix(".npy").exists():
                    with torch.inference_mode():
                        r = restore(n, s)
                        y = torch.cat([physical(r, raw(d, ix, "cpu"))
                                       for ix in np.array_split(np.arange(len(d.r)), 64)])
                        assert y.isfinite().all()
                        np.save(p.with_suffix(".npy"), y.numpy())
                fit.run(t, d, n, s, None)
