"""CPU replay without executing old module-level initializers."""
import ast
import csv
import gzip
import torch
from torch import nn
from torch.nn import functional as F
from inputs import ARMS, CH, H, V, checked, clocks, contract, np, pd, sources


def definition(path, name, **kwargs):
    tree = ast.parse(path.read_text())
    (node,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name]
    env = dict(np=np, torch=torch, nn=nn, F=F, **kwargs)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), env)
    return env[name]


Block = definition(H.parent / "mission_objective/baselines.py", "CausalBlock")
Deploy = definition(H.parent / "mission_expanded/scoring.py", "Deploy")
P2 = definition(H.parent / "mission_phase_tcn/phase_tcn.py", "Predictor", Deploy=Deploy)


def wide(name, seed):
    # Only shapes are needed here. Strict loading supplies all parameters and buffers.
    assert name == "wide"
    b = nn.Module()
    b.base = m = nn.Module()
    m.enc = nn.GRU(13, 16, batch_first=True)
    m.project = nn.Linear(27, 53)
    m.phase = nn.Linear(4, 53, bias=False)
    m.layers = nn.Sequential(*(Block(53, d) for d in (1, 2, 4, 8, 16)))
    m.output = nn.Linear(53, 8)
    b.readout = nn.Linear(104, 3)
    b.register_buffer("history_indices", torch.empty(4, dtype=torch.long))
    b.register_buffer("mask", torch.empty(13))
    b.register_buffer("lead", torch.empty(1, 50, 1))
    return b


Forecast = definition(H / "network.py", "Forecast", build_arm=wide, w=np.ones(15))


def members():
    with (H / "members.csv").open() as fh:
        return {
            (r["model"], int(r["seed"]), int(float(r["fold"]))): r
            for r in csv.DictReader(fh)
            if r["fold"] and r["model"] in ARMS.values()
        }


def references():
    with gzip.open(H / "dates.csv.gz", "rt") as fh:
        old = {
            (r["model"], int(r["seed"]), r["date"]): [float(r[k]) for k in "pq"]
            for r in csv.DictReader(fh)
            if r["split"] == "train" and r["band"] == "120-200" and r["model"] in ARMS.values()
        }
    v = pd.read_csv(V / "effects_groups.csv.gz")
    return old, v[v.band == "120-200"].set_index(["model", "seed", "flight"])


def load(f, s, tag, stats, origins):
    arm = ARMS[tag]
    m = members()[arm, s, f]
    c = contract.loc[f, s]
    files = []
    for ext, field in [("pt", "weights"), ("npy", "prediction")]:
        path, digest = sources[f"{arm}_{s}_fold{f}.{ext}"]
        assert str(path) == m[field]
        with (H / "sha256.csv").open() as fh:
            line = next(line for line in fh if line.startswith(str(path) + ","))
            assert line.strip().split(",")[-1] == digest
        files.append(checked(path))
    ck = torch.load(files[0], map_location="cpu", weights_only=False)
    assert (ck["arm"], ck["fold"], ck["seed"], ck["step"], ck["sample_sha"]) == (
        arm,
        f,
        s,
        8000,
        c.sampler,
    )
    assert m["sampler"] == c.sampler and abs(ck["f0"] - c.f0) < 1e-12
    assert ck["stats"] == stats and ck["clock"] == clocks[f]
    pred = np.load(files[1], mmap_mode="r")
    assert pred.shape == (len(origins), 50, 8) and pred.dtype == np.float32
    return ck, pred


def reconcile(raw, pred, truth, tag, s, refs):
    old, v = refs
    daily = {}
    err = 0
    for (date, fl), i in raw.groupby(["date", "flight"]).indices.items():
        y = pred[i, 5:10, 5:7]
        rmse = np.sqrt(((y - truth[i]) ** 2).mean((0, 1), dtype=float))
        mse = ((y.astype(float) - truth[i]) ** 2).mean((0, 1))
        daily.setdefault(date, []).append(rmse)
        err = max(err, abs(mse - v.loc[(tag, s, fl), ["p2", "q2"]].values).max())
    e = max(abs(np.mean(vals, 0) - old[ARMS[tag], s, date]).max() for date, vals in daily.items())
    assert max(e, err) < 1e-8, (e, err)
    return dict(v21=e, v25=err)


def encoder(ck):
    # Avoid Predictor.__init__ calling the default settings() loader.
    enc = P2.__new__(P2)
    Deploy.__init__(enc, None, "P2", "D2", ck["stats"], ck["clock"])
    enc.variant = "P2"
    enc.mask4 = torch.tensor([1, 1, 0, 0])
    return enc.eval()


def modulation(net, waves, ids, ys, pre, local):
    C = waves["C"][ids].reshape(-1, 5, 2, 4, 6) / ys[CH]
    a, b = C.transpose(2, 0, 1, 3, 4)
    co, si = waves["psi"][ids].reshape(-1, 5, 2, 4, 1).transpose(2, 0, 1, 3, 4)
    layer = net.read[0]
    W = layer.weight.numpy().astype(float)
    u, v = W[:, :48].reshape(32, 2, 4, 6).transpose(1, 0, 2, 3)
    # Contract over channels first to avoid a large sample x time x unit x harmonic x channel array.
    dot = lambda z, w: np.einsum("nthc,rhc->ntrh", z, w)
    mod = (
        (dot(a, u) + dot(b, v)) * co.transpose(0, 1, 3, 2)
        + (dot(a, v) - dot(b, u)) * si.transpose(0, 1, 3, 2)
    ).sum(-1)
    z = waves["Z"][ids].reshape(-1, 5, 8, 6) / ys[CH]
    direct = z.reshape(-1, 5, 48) @ W[:, :48].T
    alg = abs(mod - direct).max()
    assert alg < 1e-10
    rotated = abs(pre[0][:, :, :48] - z.reshape(-1, 5, 48)).max()
    preact = abs(mod + local @ W[:, 48:].T + layer.bias.numpy() - pre[1]).max()
    assert max(rotated, preact) < 1e-4, (rotated, preact)
    return dict(algebra=alg, rotation=rotated, preactivation=preact)


@torch.inference_mode()
def replay(ck, tag, s, frame, inputs, waves, archive):
    net = Forecast(ck["arm"], s, ck["f0"])
    net.load_state_dict(ck["network"], strict=True)
    net.eval()
    enc = encoder(ck)
    assert (net.gate[:, 5:10] == 1).all()
    taps = {}

    def capture(cell, args):
        taps["local"] = args[0].reshape(-1, 24, 23)[:, 5:10].contiguous().numpy()

    net.cell.register_forward_pre_hook(capture)
    if tag == "F":

        def track(layer, args, out):
            taps["pre"] = (args[0][:, 5:10].numpy(), out[:, 5:10].numpy())

        net.read[0].register_forward_hook(track)
    sample = np.concatenate(
        [
            i[np.linspace(0, len(i) - 1, 6, dtype=int)]
            for i in frame.groupby("date").indices.values()
        ]
    )
    ids = np.arange(len(frame)) if tag == "WD" else sample

    def run(i, k=10):
        y, head, u, o = [torch.from_numpy(x[i]) for x in inputs]
        assert y.shape[1] == 26
        # Mask every reference beyond the allowed prefix before calling P2.
        u[:, 26 + k :] = 0
        h, t = enc.encode_inputs(y, head, u, o, None)
        angle = enc.angles(u, o)[:, 5:10]
        forecast = net(h, t, o)[:, 5:10] * enc.ys + enc.ym
        return forecast.numpy(), taps["local"], angle.numpy()

    values, local, theta = [
        np.concatenate(z)
        for z in zip(*(run(i) for i in np.array_split(ids, int(np.ceil(len(ids) / 128)))))
    ]
    checks = dict(
        replay=abs(values - archive[ids]).max(), phase=abs(theta - waves["phase"][ids]).max()
    )
    assert checks["replay"] <= 6e-5 and checks["phase"] < 1e-10, checks
    if tag == "F":
        checks.update(modulation(net, waves, ids, enc.ys.numpy(), taps["pre"], local))
    p, l, t = run(sample)
    prefix = 0
    for k in range(6, 10):
        a, b, c = run(sample, k)
        j = k - 5
        prefix = max(
            prefix,
            abs(p[:, :j] - a[:, :j]).max(),
            abs(l[:, :j] - b[:, :j]).max(),
            abs(t[:, :j] - c[:, :j]).max(),
        )
    assert prefix <= 1e-6
    return local, dict(checks, prefix=prefix, replayed=len(ids))
