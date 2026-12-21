from model29 import *
from idle import occupied
import fit21 as fit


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
        for n, arm in zip(prior, ["M14M10_T3", "B-V24"]):
            c = checkpoint(path(n, s))
            assert (c["arm"], c["seed"], c["step"], c["fold"]) == (arm, s, 8000, None)
            assert all(c[k] == ck[k] for k in ["stats", "sample_sha", "clock"])
        models = [candidate(n, s, f0) for n in narrow]
        for k, p in models[0].base.state_dict().items():
            other = models[1].base.state_dict()[k]
            assert p.equal(other) and p.data_ptr() != other.data_ptr()
        for n, model in zip(narrow, models):
            orig = template(n, s, f0).state_dict()
            changed = tuple("base.base." + k + "." for k in ("project", "phase", "layers", "output"))
            assert orig.keys() == model.state_dict().keys()
            for k, p in model.state_dict().items():
                if not k.startswith(changed):
                    assert p.equal(orig[k]), k
            assert model.weight.shape == (24, 8, 248 if n == "F-32" else 56)
            assert model.read[0].in_features == 71 and not model.base.base.phase.weight.count_nonzero()
            count = sum(p.numel() for p in model.parameters() if p.requires_grad)
            w_count = sum(p.numel() for p in model.base.parameters())
            h_count = sum(p.numel() for p in model.read.parameters())
            assert count == counts[n] and w_count == 24211 and h_count == 2370
            assert count - w_count - h_count == (64128 if n == "F-32" else 41088)
            r = wrapper(model, ck["stats"], ck["clock"])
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
                assert model.weight.grad.norm() > 0 and loss.isfinite()
                opt.step()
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
        assert len(pd.read_csv("initial.csv")) == len(narrow) * len(SEEDS)
        fit.Forecast = candidate
        fit.L = L
        fit.weight = lambda n, s, f: path("W" if n == "B1" else n, s)
        for i, s in enumerate(SEEDS):
            if i % 2 != int(net.device):
                continue
            for n in narrow:
                p = path(n, s)
                if p.exists() and not p.with_suffix(".npy").exists():
                    with torch.inference_mode():
                        r = restore(n, s)
                        y = torch.cat([physical(r, raw(d, ix, "cpu"))
                                       for ix in np.array_split(np.arange(len(d.r)), 64)])
                        assert y.isfinite().all()
                        np.save(p.with_suffix(".npy"), y.numpy())
                fit.run(t, d, n, s, None)
