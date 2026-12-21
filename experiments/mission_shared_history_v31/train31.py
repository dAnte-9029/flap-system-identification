from model31 import *
from idle import occupied
import fit21 as fit


@torch.no_grad()
def probe(model, ref, args, n):
    h, t, o = args
    for p in (model.weight, model.bias, model.velocity, model.read[-1].weight, model.read[-1].bias):
        p.normal_(std=.03)
    projections, encodings = [], []
    hook = ref.base.base.output.register_forward_hook(lambda _, x, y: projections.append(y))
    b, _ = ref.parts(*args)
    hook.remove()
    hook = model.base.base.enc.register_forward_hook(lambda _, x, y: encodings.append(y[1][0]))
    actual, c = model.parts(*args)
    hook.remove()
    assert len(encodings) == 1 and actual.equal(b)
    e = encodings[0]
    assert e.shape == (len(h), 16)
    local = torch.cat([b, projections[0], t], 2)[:, :24]
    z = (ref.init(h.flatten(1)) if n == A else model.init_shared(e)).tanh()
    states = model.states(h, e, local)
    if n != B:
        assert states.equal(z[:, None].expand(-1, 24, -1))
    pq = model.read(torch.cat([ref.periodic(h, t, o), local], 2))
    x = torch.cat([h[:, j, :8] for j in range(24)], 1)
    expected = []
    for k in range(24):
        s = ref.cell(local[:, k:k+1], z.unsqueeze(0))[0][:, 0] if n == B else z
        torch.testing.assert_close(states[:, k], s)
        u = torch.cat([h[:, 25, :8], h[:, 24, :8], b[:, k], s], 1)
        y = nn.functional.linear(u, model.weight[k], model.bias[k])
        y[:, 2:5] += x @ model.velocity[k].T
        y[:, 5:7] += pq[:, k]
        expected.append(y)
    diff = (c - torch.stack(expected, 1)).abs().max().item()
    assert diff < 2e-6
    return diff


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
        for n, arm in zip(prior, [R, "M14M10_T3"]):
            c = checkpoint(path(n, s))
            assert (c["arm"], c["seed"], c["step"], c["fold"]) == (arm, s, 8000, None)
            assert all(c[k] == ck[k] for k in ["stats", "sample_sha", "clock"])
        ref = prev.Candidate(R, s, f0)
        models = {n: Candidate(n, s, f0) for n in new}
        for p, q in zip(models[B].init_shared.parameters(), models[C].init_shared.parameters()):
            assert p.equal(q) and p.data_ptr() != q.data_ptr()
        for n, model in models.items():
            assert hasattr(model, "cell") == (n == B)
            assert hasattr(model, "init") == (n == A)
            for k, p in model.state_dict().items():
                if not k.startswith("init_shared."):
                    assert p.equal(ref.state_dict()[k]), k
            assert model.weight.shape == (24, 8, 56) and model.velocity.shape == (24, 3, 192)
            assert model.read[0].in_features == 71 and model.strategy == "T3"
            count = sum(p.numel() for p in model.parameters() if p.requires_grad)
            assert count == counts[n]
            assert sum(p.numel() for p in model.base.parameters()) == 61171
            assert sum(p.numel() for p in model.read.parameters()) == 2370
            r = wrapper(model, ck["stats"], ck["clock"])
            diff = probe(model, ref, encode(r, raw(t, plans[32][2][0], "cpu")), n)
            # Restore pristine zero readouts, then exercise the optimizer.
            model = Candidate(n, s, f0)
            r = wrapper(model, ck["stats"], ck["clock"])
            watch = [model.base.base.enc, model.init if n == A else model.init_shared]
            if n == B:
                watch.append(model.cell)
            before = [next(mod.parameters()).detach().clone() for mod in watch]
            opt = torch.optim.Adam(model.parameters(), lr=0.001)
            for step, ix in enumerate(plans[32][2][:3]):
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
                assert loss.isfinite()
                for mod in (watch if step else watch[:1]):
                    assert next(mod.parameters()).grad.norm() > 0
                opt.step()
            assert all(not p.equal(next(mod.parameters())) for p, mod in zip(before, watch))
            rows.append([n, s, count, count-61171-2370, sha, 3, diff])
    pd.DataFrame(rows, columns="model seed parameters D sampler debug_steps probe_max".split()).to_csv(
        "initial.csv", index=False
    )


if __name__ == "__main__":
    if sys.argv[1] == "debug":
        if occupied():
            raise SystemExit(75)
        net.gpu()
        debug(Data("train"), Data("dev"))
    else:
        if occupied():
            raise SystemExit(75)
        net.gpu()
        s = int(sys.argv[1])
        assert s in SEEDS and len(pd.read_csv("initial.csv")) == len(new)*len(SEEDS)
        t, d = Data("train"), Data("dev")
        fit.Forecast = Candidate
        fit.L = L
        fit.weight = lambda n, s, f: path("W" if n == "B1" else n, s)
        for n in new:
            p = path(n, s)
            if p.exists():
                if not p.with_suffix(".npy").exists():
                    with torch.inference_mode():
                        r = restore(n, s)
                        y = torch.cat([physical(r, raw(d, ix, "cpu"))
                                       for ix in np.array_split(np.arange(len(d.r)), 64)])
                        assert y.isfinite().all()
                        np.save(p.with_suffix(".npy"), y.numpy())
                continue
            if occupied():
                raise SystemExit(75)
            net.gpu()
            with p.with_suffix(".gpu").open("a") as stream:
                print(net.device, torch.cuda.get_device_properties(0).uuid, file=stream)
            fit.run(t, d, n, s, None)
