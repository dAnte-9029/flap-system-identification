from model30 import *
from idle import occupied
import fit21 as fit


def probe(model, orig, args, replicate):
    h, t, o = args
    core = orig.base.base
    stack = model.base.base.layers
    ctx = torch.cat([h[:, -1, :8], core.enc(h)[1][0]], 1)
    tokens = core.project(torch.cat([ctx[:, None].expand(-1, 50, -1), t[:, :, :3]], 2))
    tokens = (tokens + core.phase(t[:, :, 3:])).detach()
    if not replicate:
        assert model(*args).equal(orig(*args))
    for scale in (0., 0.25):
        with torch.no_grad():
            stack.a.copy_(torch.linspace(-scale, scale, 53))
        # Independent V24-style reference using the original five blocks.
        x = tokens.transpose(1, 2).requires_grad_()
        z = x + torch.stack([stack.a.detach() * (k / 50) for k in range(1, 51)], 1)
        for block, pad in zip(core.layers, (2, 4, 8, 16, 32), strict=True):
            assert block.pad == pad
            conv = block.conv(nn.functional.pad(z, (pad, 0),
                              mode="replicate" if replicate else "constant"))
            mix = z + block.mix(nn.functional.gelu(conv))
            z = block.norm(mix.transpose(1, 2)).transpose(1, 2)
        actual = stack(x)
        torch.testing.assert_close(actual, z)
        grads = [torch.autograd.grad(v[:, 0].sum(), x)[0] for v in (actual, z)]
        torch.testing.assert_close(*grads, atol=2e-5, rtol=2e-5)
        b, _ = model.parts(*args)
        assert b.equal(model.base(h, t))
        pred = h[:, -1:, :8] + core.output(z.transpose(1, 2))
        taps = (h.index_select(1, orig.base.history_indices) * orig.base.mask).flatten(1)
        taps = taps[:, None].expand(-1, 50, -1)
        pred[:, :, 2:5] += orig.base.readout(torch.cat([taps, taps * orig.base.lead], 2))
        torch.testing.assert_close(b, pred)
    with torch.no_grad():
        stack.a.zero_()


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
        for n, arm in zip(prior, ["WH", "B-V24", "M14M10_T3"]):
            c = checkpoint(path(n, s))
            assert (c["arm"], c["seed"], c["step"], c["fold"]) == (arm, s, 8000, None)
            assert all(c[k] == ck[k] for k in ["stats", "sample_sha", "clock"])
        models = [candidate(n, s, f0) for n in new]
        for k, p in models[0].state_dict().items():
            other = models[1].state_dict()[k]
            assert p.equal(other) and p.data_ptr() != other.data_ptr()
        for n, model in zip(new, models):
            orig = old.WH("WH", s, f0)
            state = model.state_dict()
            assert state.keys() - orig.state_dict().keys() == {"base.base.layers.a"}
            assert all(state[k].equal(v) for k,v in orig.state_dict().items())
            a = model.base.base.layers.a
            assert not a.count_nonzero() and model.read[0].in_features == 71
            count = sum(p.numel() for p in model.parameters() if p.requires_grad)
            w_count = sum(p.numel() for p in model.base.parameters())
            h_count = sum(p.numel() for p in model.read.parameters())
            assert count == counts[n] and w_count == 61224 and h_count == 2370
            assert count == w_count + h_count
            r = wrapper(model, ck["stats"], ck["clock"])
            probe(model, orig, encode(r, raw(t, plans[32][2][0], "cpu")), n == "WH-TR")
            opt = torch.optim.Adam(model.parameters(), lr=0.001)
            for ix in plans[32][2][:3]:
                x = raw(t, ix, "cpu")
                args = encode(r, x)
                assert [a.shape[1:] for a in args] == [(26, 13), (50, 7), (2,)]
                b, c = model.parts(*args)
                assert b.shape == (len(ix), 50, 8) and c.shape == (len(ix), 24, 8)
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
                assert a.grad.norm() > 0 and loss.isfinite()
                assert not c[:, :, [0, 1, 2, 3, 4, 7]].count_nonzero()
                opt.step()
            assert a.norm() > 0
            rows.append([n, s, count, sha, 3, w_count, h_count])
    pd.DataFrame(rows, columns="model seed parameters sampler debug_steps W H".split()).to_csv(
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
        assert len(pd.read_csv("initial.csv")) == len(new) * len(SEEDS)
        fit.Forecast = candidate
        fit.L = L
        fit.weight = lambda n, s, f: path("W" if n == "B1" else n, s)
        for s in (17, 42, 23):
            for n in new:
                p = path(n, s)
                if p.exists() and not p.with_suffix(".npy").exists():
                    with torch.inference_mode():
                        r = restore(n, s)
                        y = torch.cat([physical(r, raw(d, ix, "cpu"))
                                       for ix in np.array_split(np.arange(len(d.r)), 64)])
                        assert y.isfinite().all()
                        np.save(p.with_suffix(".npy"), y.numpy())
                fit.run(t, d, n, s, None)
