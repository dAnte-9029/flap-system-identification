from idle import occupied
import time, hashlib, itertools
from network import *


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def run(t, d, name, s, f):
    path = weight(name, s, f)
    tag = path.stem
    out = L / (tag + ".npy")
    if path.exists() and out.exists():
        return
    if occupied():
        raise SystemExit(75)
    ii = np.flatnonzero(t.r.fold != f) if f is not None else np.arange(len(t.r))
    if f is not None:
        d = t
    jj = np.flatnonzero(d.r.fold == f) if f is not None else np.arange(len(d.r))
    assert not set(t.r.date[ii]) & set(d.r.date[jj])
    ck = checkpoint(weight("B1", s, f))
    f0 = t.phase[ii, 1].mean(dtype=float)
    model = Forecast(name, s, f0)
    if model.strategy == "T1":
        model.base.load_state_dict(ck["network"])
        model.base.requires_grad_(False)
    ref = wrapper(model, ck["stats"], ck["clock"]).cuda()
    model.train()
    x = encode(ref, raw(t, ii, "cuda"))
    y = (torch.tensor(t.y[ii, 26:], device="cuda") - ref.ym) / ref.ys
    vx = encode(ref, raw(d, jj, "cuda"))
    vy = torch.tensor(d.y[jj, 26:], device="cuda")
    wgt = torch.tensor(ck["stats"]["weights"], device="cuda", dtype=torch.float32)
    plans, _ = v16.fit.sampling_plan(t.r.iloc[ii], s, 8000, False)
    sha = hashlib.sha256(b"".join(a[2].astype("<i8").tobytes() for a in plans.values())).hexdigest()
    assert sha == ck["sample_sha"]
    lr = torch.tensor(0.001, device="cuda")
    params = [p for p in model.parameters() if p.requires_grad]
    groups = (
        [
            [p for n, p in model.named_parameters() if n.startswith("base.") == flag]
            for flag in [True, False]
        ]
        if model.strategy == "T3"
        else [params]
    )
    opt = torch.optim.Adam(params, lr=lr, capturable=True, fused=True)
    resume = L / (tag + ".resume")
    logs = []
    last = 0
    elapsed = 0
    if resume.exists():
        r = checkpoint(resume)
        model.load_state_dict(r["net"])
        opt.load_state_dict(r["opt"])
        opt.param_groups[0]["lr"] = lr
        last, logs, elapsed = r["step"], r["logs"], r["elapsed"]

    def losses(ix):
        # Separate the backbone and branch gradient paths in T3. Each is clipped independently.
        b, c = model.parts(*(a[ix] for a in x))
        e = b - y[ix]
        local = e[:, : model.steps]
        if model.strategy == "T3":
            local = local.detach()
        local = ((local + model.gate * c).square() * wgt).mean()
        if model.regularized:
            local = local + (model.gate * (1 - model.gate) * c.square() * wgt).mean()
        far = (e[:, model.steps :].square() * wgt).mean()
        total = (
            (e.square() * wgt).mean() + local
            if model.strategy == "T3"
            else (model.steps * local + (50 - model.steps) * far) / 50
            if model.regularized
            else 0.3 * local + 0.7 * far
        )
        return total, local, far

    def diagnostic(k):
        ix = torch.linspace(0, len(ii) - 1, 256, device="cuda").long()
        info = dict(step=k)
        if model.strategy != "T1":
            total, a, b = losses(ix)

            def grad(z):
                return torch.cat(
                    [
                        g.flatten()
                        for g in torch.autograd.grad(
                            z, model.base.parameters(), retain_graph=True, allow_unused=True
                        )
                        if g is not None
                    ]
                )

            if model.strategy == "T3":
                assert all(
                    g is None for g in torch.autograd.grad(a, model.base.parameters(), allow_unused=True)
                )
                a = ((model.base(x[0][ix], x[1][ix])[:, :15] - y[ix, :15]).square() * wgt).mean()
            g, h = grad(0.3 * a), grad(0.7 * b)
            info.update(
                cos=float(nn.functional.cosine_similarity(g, h, dim=0)),
                near_norm=g.norm().item(),
                far_norm=h.norm().item(),
            )
        with torch.no_grad():
            for split, xx, yy in [("train", x, y * ref.ys + ref.ym), ("eval", vx, vy)]:
                ids = torch.linspace(0, len(yy) - 1, 512, device="cuda").long()
                err = (model(*(a[ids] for a in xx)) * ref.ys + ref.ym - yy[ids]).square()
                for band, (lo, hi) in bands.items():
                    for label, sl in [("v", slice(2, 5)), ("w", slice(5, 8))]:
                        info[f"{split}_{band}_{label}"] = err[:, lo:hi, sl].sum(-1).mean().sqrt().item()
        return info

    start = time.monotonic()
    for bs, (indices, _, _, first) in plans.items():
        ix = torch.zeros(bs, dtype=torch.long, device="cuda")
        total = torch.zeros((), device="cuda")

        def update():
            opt.zero_grad(set_to_none=False)
            loss = losses(ix)[0]
            loss.backward()
            for group in groups:
                torch.nn.utils.clip_grad_norm_(group, 1.0)
            opt.step()
            total.add_(loss.detach())

        for j, index in enumerate(indices):
            k = j + first
            if k <= last:
                continue
            ix.copy_(index)
            lr.fill_(v16.fit.schedule(k))
            pos = k - max(last + 1, first)
            if pos == 0:
                update()
            elif pos == 1:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    update()
                graph.replay()
            else:
                graph.replay()
            if k == 1 or k % 800 == 0:
                assert int(next(iter(opt.state.values()))["step"]) == k and total.isfinite().item()
                if k == 1:
                    print(tag, k, total.item(), flush=True)
                    continue
                info = diagnostic(k)
                elapsed_now = elapsed + time.monotonic() - start
                logs.append(dict(**info, l2=total.item() / 800, seconds=elapsed_now, lr=lr.item()))
                total.zero_()
                if k % 1600 == 0 and k < 8000:
                    atomic(
                        resume,
                        dict(
                            step=k,
                            net=model.state_dict(),
                            opt=opt.state_dict(),
                            logs=logs,
                            elapsed=elapsed_now,
                        ),
                    )
                    if occupied():
                        raise SystemExit(75)
        if first + len(indices) - 1 > last:
            del graph
    pd.DataFrame(logs).to_csv(L / (tag + ".csv"), index=False)
    atomic(
        path,
        dict(
            network=model.state_dict(),
            arm=name,
            seed=s,
            fold=f,
            step=8000,
            stats=ck["stats"],
            clock=ck["clock"],
            sample_sha=sha,
            f0=f0,
        ),
    )
    model.eval()
    with torch.no_grad():
        pred = (
            torch.cat([model(*a) * ref.ys + ref.ym for a in zip(*(q.split(256) for q in vx))])
            .cpu()
            .numpy()
        )
    assert np.isfinite(pred).all()
    with out.with_suffix(".tmp").open("wb") as stream:
        np.save(stream, pred)
    out.with_suffix(".tmp").replace(out)
    resume.unlink(missing_ok=True)
    print(tag, elapsed_now, flush=True)


if __name__ == "__main__":
    gpu()
    t = Data("train")
    d = Data("dev")
    names = sys.argv[2:]
    folds = range(3) if sys.argv[1] == "fold" else [None]
    for i, (f, s, name) in enumerate(itertools.product(folds, SEEDS, names)):
        if i % 2 == int(device):
            run(t, d, name, s, f)
