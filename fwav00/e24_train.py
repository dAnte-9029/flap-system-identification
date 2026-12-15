"""One worker per free visible GPU. Resume at complete job boundaries."""
import os

for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[name] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import copy, hashlib, json, random, subprocess, sys, time, queue, concurrent.futures
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from e21_run import load, LOCAL, OUT
from e21_models import scales
from e24_model import Motion, Cell, Simulator, valid

ROOT = LOCAL.with_name("fwav00-e24")
DEST = OUT.with_name("diagnostics_e24")
DAYS = [6, 11, 12, 13, 15, 16, 18]
SEEDS = [17, 29, 43]
CONFIG = dict(
    steps=2000,
    batch=128,
    lr=0.001,
    weight_decay=0.0001,
    clip=1,
    days=DAYS,
    seeds=SEEDS,
    stage2_offset=1000,
    dtype="float32",
    tf32=False,
    deterministic=True,
    cublas=":4096:8",
    optimizer="AdamW",
    torch=str(torch.__version__),
    numpy=np.__version__,
    python=sys.version,
    cuda=torch.version.cuda,
)


def identity():
    h = hashlib.sha256(json.dumps(CONFIG).encode())
    for name in ["e24_train", "e24_model", "e21_models", "e21_run"]:
        h.update(Path(__file__).with_name(name + ".py").read_bytes())
    return h.hexdigest()


def folder(day, seed):
    return ROOT / f"d{day}_s{seed}"


def fold(day):
    df, t, _ = load("data")
    fit = load(f"fit{day}")
    ix = fit["train"]
    np.testing.assert_array_equal(ix, df.index[df.day != day])
    tr = df.loc[ix]
    assert 26 not in set(df.fid) and set(tr.day) == set(DAYS + [14]) - {day}
    assert len(ix) == pd.read_csv(OUT / "training.csv").set_index("day").loc[day, "n"]
    a = t[ix]
    w = 1 / (tr.day.nunique() * tr.groupby("day").day.transform("size").to_numpy())
    stats, rms = scales(a, w)
    for x, y in zip([*stats, rms], [*fit["stats"], fit["rms"]]):
        np.testing.assert_allclose(x, y, atol=1e-9, rtol=1e-9)
    np.testing.assert_array_equal(
        fit["bounds"], [f(a[:, 5:15, :4], axis=(0, 1)) for f in (np.min, np.max)]
    )
    return tr, a, fit


def batches(tr, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    days, idx, count = np.unique(tr.day, return_inverse=True, return_counts=True)
    order = np.argsort(idx, kind="stable")
    offsets = count.cumsum() - count
    picks = np.random.randint(len(days), size=(2000, 128))
    return order[offsets[picks] + np.random.randint(count[picks])]


def snapshot(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def check_weights(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]) and torch.isfinite(a[k]).all()


def optimize(nets, indices, objective, log):
    opts = [
        torch.optim.AdamW(n.parameters(), lr=0.001, weight_decay=0.0001)
        for n in nets.values()
    ]
    first = [snapshot(n) for n in nets.values()]
    ix = indices[0].clone()

    def backward():
        for o in opts:
            o.zero_grad(set_to_none=True)
        losses, ok = objective(ix)
        for loss, net in zip(losses, nets.values()):
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            ok = ok & torch.isfinite(norm)
        return torch.stack(losses), ok

    graph = torch.cuda.CUDAGraph()
    history = []
    for j, b in enumerate(indices.unbind()):
        ix.copy_(b)
        if j < 3:
            losses, ok = backward()
        else:
            if j == 3:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    losses, ok = backward()
            graph.replay()
        if not ok.item():
            raise FloatingPointError((log, j))
        for opt in opts:
            opt.step()
        history.append(losses.detach().cpu().tolist())
        if j == 0:
            for before, n in zip(first, nets.values()):
                assert all(
                    p.is_cuda and p.dtype == torch.float32 for p in n.parameters()
                )
                assert any(
                    not torch.equal(v, before[k]) for k, v in snapshot(n).items()
                )
            print(log, "first CUDA update verified", history[-1], flush=True)
        if (j + 1) % 500 == 0:
            print(log, j + 1, history[-1], flush=True)
    np.save(log, np.array(history))
    result = {}
    for i, (key, net) in enumerate(nets.items()):
        steps = {int(s["step"].item()) for s in opts[i].state.values()}
        assert steps == {2000} and len(opts[i].state) == len(list(net.parameters()))
        result.update(
            {
                key + "_steps": steps.pop(),
                key + "_first": history[0][i],
                key + "_last": history[-1][i],
                key + "_params": sum(p.numel() for p in net.parameters()),
                key + "_first_cuda_changed": True,
            }
        )
    return result


def train(day, seed):
    start = time.monotonic()
    path = folder(day, seed)
    path.mkdir(exist_ok=True)
    assert not (path / "done.json").exists()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)
    tr, a, fit = fold(day)
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device="cuda")
    data, mode, norm = (
        tensor(a),
        tensor((tr["mode"].values == 15)[:, None]),
        tensor(fit["rms"]),
    )
    info = dict(
        day=day,
        seed=seed,
        heading_seed=seed + 1000,
        windows=len(a),
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        device=torch.cuda.get_device_name(),
        identity=identity(),
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
    )

    def sample(s):
        ix = batches(tr, s)
        np.save(path / f"rows{s}", tr.index.to_numpy()[ix])
        return torch.as_tensor(ix, device="cuda")

    ix = sample(seed)
    net = Motion().cuda()
    sim = Simulator(fit, net, {})

    def motion(i):
        batch = data[i]
        pred = sim.motion(batch, mode[i])
        return [((pred - batch[:, 6:, :4]) / norm[:, :4]).square().mean()], valid(
            pred
        ).all()

    info.update(optimize({"M": net}, ix, motion, path / "motion"))
    net.requires_grad_(False).eval()
    frozen = snapshot(net)
    torch.save(frozen, path / "frozen.pt")
    paths = torch.cat(
        [sim.motion(x, m) for x, m in zip(data.split(1024), mode.split(1024))]
    )
    assert valid(paths).all() and not paths.requires_grad
    ix = sample(seed + 1000)
    p = Cell().cuda()
    sim.heads = {"P": p, "D": copy.deepcopy(p)}
    initial = {k: snapshot(n) for k, n in sim.heads.items()}
    check_weights(*initial.values())
    torch.save(initial, path / "initial.pt")

    def headings(i):
        batch, m, x = data[i], mode[i], paths[i]
        ys = [sim.heading(k, batch, m, x) for k in sim.heads]
        return [
            ((y - batch[:, 6:, 4:5]) / norm[:, 4:5]).square().mean() for y in ys
        ], torch.isfinite(torch.stack(ys)).all()

    info.update(optimize(sim.heads, ix, headings, path / "heading"))
    check_weights(frozen, snapshot(net))
    models = {"M": net, **sim.heads}
    torch.save({k: snapshot(n) for k, n in models.items()}, path / "final.pt")
    stored = torch.load(path / "final.pt", weights_only=True)
    for k, n in models.items():
        check_weights(stored[k], snapshot(n))
    info["seconds"] = time.monotonic() - start
    tmp = path / "pending"
    tmp.write_text(json.dumps(info))
    tmp.replace(path / "done.json")
    print(info, flush=True)


def complete(d, s):
    path = folder(d, s)
    if not (path / "done.json").exists():
        return None
    info = json.loads((path / "done.json").read_text())
    assert (info["day"], info["seed"], info["identity"]) == (d, s, identity())
    state = torch.load(path / "final.pt", weights_only=True)
    for k in "MPD":
        assert info[k + "_steps"] == 2000 and all(
            torch.isfinite(v).all() for v in state[k].values()
        )
    return info


def free():
    busy = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True,
    )
    gpus = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    for line in gpus.splitlines():
        i, uuid, util = line.split(", ")
        if visible is None or {i, uuid}.intersection(visible.split(",")):
            if uuid not in busy and int(util) < 10:
                yield uuid


def launch():
    ROOT.mkdir(mode=0o700, exist_ok=True)
    jobs = queue.Queue()
    for d in DAYS:
        for s in SEEDS:
            if not complete(d, s):
                jobs.put((d, s))

    def worker(gpu):
        while not jobs.empty():
            try:
                d, s = jobs.get_nowait()
            except queue.Empty:
                return
            print(gpu, d, s, flush=True)
            with (ROOT / f"{d}_{s}.log").open("a") as log:
                subprocess.run(
                    [sys.executable, __file__, str(d), str(s)],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            assert complete(d, s)

    if not jobs.empty():
        devices = list(free())
        assert devices, "No free visible CUDA device"
        with concurrent.futures.ThreadPoolExecutor(len(devices)) as pool:
            list(pool.map(worker, devices))
    assert all(complete(d, s) for d in DAYS for s in SEEDS)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        launch()
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            train(*map(int, sys.argv[1:]))
