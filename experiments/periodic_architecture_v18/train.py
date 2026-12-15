from pathlib import Path
import sys, time

OUT = Path(__file__).resolve().parent
V13 = (
    OUT.parents[2]
    / "periodic-dynamics-architecture-comparison-v13/experiments/periodic_architecture_v13"
)
sys.path.insert(0, str(V13))
from models13 import *
from evaluate12 import validate

WORK = OUT / "local"
WORK.mkdir(exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(WORK / "mpl")
BASE = pd.concat(
    [pd.read_csv(V13 / f"results/baseline{i}.csv") for i in range(2)]
).set_index(["model", "seed"])
MODES = ["Original", "Wide", "Current", "Separate"]


class Wide(nn.Sequential):
    def forward(self, h, x, past, mode):
        return h + super().forward(h)


def original(m, s):
    row = BASE.loc[m, s]
    path = V13 / row.path
    assert digest(path) == row.sha256
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert (ck["model"], ck["arm"], ck["seed"]) == (m, "C1", s)
    net = construct(
        m, "RU" if m in R else "Full", s, *map(torch.tensor, model_data.stats("C1"))
    )
    for k in ("mean", "scale"):
        assert torch.equal(getattr(net, k), ck["state"][k])
    net.load_state_dict(ck["state"])
    return net.eval()


def build(base, v, s):
    net = deepcopy(base)
    net.encoder.requires_grad_(False)
    if v == "Wide":
        w = net.encoder.width
        torch.manual_seed(s + 13000)
        net.branch = Wide(nn.Linear(w, 13), nn.SiLU(), nn.Linear(13, w, bias=False))
        nn.init.zeros_(net.branch[-1].weight)
        net.mode = "Current"
    elif v in ADD:
        net.branch = Branch(net.encoder.width, s)
        net.mode = v
    return net


def train(m, s, v, data, val, flights, device, end):
    uid = f"{m}_{v}_{s}"
    path = WORK / (uid + ".pt")
    torch.manual_seed(s)
    base = original(m, s)
    net = build(base, v, s).to(device)
    base.to(device)

    def frozen():
        for k, t in base.state_dict().items():
            if not k.startswith("increment."):
                assert torch.equal(t, net.state_dict()[k]), k

    with torch.no_grad():
        h, y, u = [x[:256] for x in data[:3]]
        assert torch.equal(net(h, u, y), base(h, u, y))
    params = [p for p in net.parameters() if p.requires_grad]
    count = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=0.0003, weight_decay=0.0001, fused=True)
    gen = torch.Generator(device=device).manual_seed(s)
    rows = []
    best = None
    if path.exists():
        snap = torch.load(path, map_location=device, weights_only=True)
        net.load_state_dict(snap["state"])
        opt.load_state_dict(snap["opt"])
        gen.set_state(snap["gen"].cpu())
        rows, best = snap["rows"], snap["best"]
        if len(rows) >= end:
            return
    static = [x[:256].clone() for x in data]

    def run():
        loss = model_data.native_loss(net, static).mean()
        loss.backward()
        return loss

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        ref = run()
    grad = net.increment.weight.grad.clone()
    opt.zero_grad(set_to_none=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = run()
    graph.replay()
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(net.increment.weight.grad, grad)
    vg = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(vg):
        vl = model_data.native_loss(net, static)
    print(uid, count, "smoke OK", loss.item(), flush=True)
    start = time.monotonic()
    for ep in range(len(rows) + 1, end + 1):
        ix = torch.randperm(10383, generator=gen, device=device)
        ix = torch.cat([ix, ix[:113]])
        losses = []
        for sel in ix.split(256):
            for buf, arr in zip(static, data):
                torch.index_select(arr, 0, sel, out=buf)
            graph.replay()
            nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        frozen()
        assert not torch.equal(net.increment.weight, base.increment.weight)
        values = []
        for i in range(0, len(flights), 256):
            for buf, arr in zip(static, val):
                buf[: len(arr[i : i + 256])].copy_(arr[i : i + 256])
            vg.replay()
            values.append(vl.clone())
        score = float(
            pd.Series(torch.cat(values)[: len(flights)].cpu().numpy())
            .groupby(flights)
            .mean()
            .mean()
        )
        if ep == 1:
            assert abs(score - validate(net, val, flights)) < 1e-5
        assert np.isfinite(score)
        rows.append(
            dict(
                member=uid,
                epoch=ep,
                train=float(np.mean(losses)),
                validation=score,
                params=count,
            )
        )
        if best is None or score < best["score"]:
            best = dict(state=deepcopy(net.state_dict()), score=score, epoch=ep)
        if ep == 1 or ep % 10 == 0:
            print(uid, ep, score, best["epoch"], time.monotonic() - start, flush=True)
            torch.save(
                dict(
                    rows=rows,
                    best=best,
                    state=net.state_dict(),
                    opt=opt.state_dict(),
                    gen=gen.get_state(),
                ),
                path.with_suffix(".tmp"),
            )
            path.with_suffix(".tmp").replace(path)
    net.load_state_dict(best["state"])
    frozen()
    assert abs(validate(net, val, flights) - best["score"]) < 1e-5


if __name__ == "__main__":
    gpu, end = map(int, sys.argv[1:])
    torch.set_num_threads(1)
    torch.cuda.set_device(gpu)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda", gpu)

    def load(part):
        return [
            torch.tensor(t, device=device) for t in model_data.inputs(part, "C1", 100)
        ]

    data, val = load("train"), load("validation")
    flights = pd.read_parquet(
        study.CACHE / "validation/windows.parquet"
    ).flight.to_numpy()
    assert (len(data[0]), len(flights)) == (10383, 2851)
    for s in SEEDS:
        for v in MODES:
            train(["gru", "lstm"][gpu], s, v, data, val, flights, device, end)
