from train import *
from evaluate12 import load_net, BEST
from collections import defaultdict

STEPS = [0, 10, 25, 50, 99]
PARTS = ["train", "validation"]


def windows(part):
    return pd.read_parquet(study.CACHE / part / "windows.parquet")


def arrays(part):
    return model_data.inputs(part, "C1", 100)


@torch.no_grad()
def extract(net, m, rc, h, y, u):
    mem = net.encoder.initialize((h - net.mean) / net.scale, u.size(1))
    state = (y - net.mean[:6]) / net.scale[:6]
    out = defaultdict(list)
    path = [state]
    for k, cmd in enumerate(((u - net.mean[6:10]) / net.scale[6:10]).unbind(1)):
        x = torch.cat([state, cmd], 1)
        z, new = net.encoder.step(x, mem)
        if k in STEPS:
            out["input"].append(x)
            out["head"].append(z)
            if rc or m == "mlp":
                out["fixed"].append(
                    torch.cat(mem, 1) if isinstance(mem, tuple) else mem
                )
            if m == "lstm":
                out["cell"].append(new[1])
                out["hc"].append(torch.cat(new, 1))
        if not rc:
            mem = new
        state = state + 0.1 * net.increment(z)
        path.append(state)
    return {k: torch.stack(v, 1) for k, v in out.items()}, torch.stack(
        path, 1
    ) * net.scale[:6] + net.mean[:6]


def frozen(m, s, rc, device):
    if rc:
        src = sibling(12) / "cache/members" / f"{m}_RC_{s}" / BEST
        return load_net(src, m, "RC", s, device)[0]
    base = original(m, s)
    # The original explicit predictor uses the encoder step for every architecture.
    net = model_data.ExplicitPredictor(m, base.mean, base.scale)
    net.load_state_dict(base.state_dict())
    return net.to(device).eval()


@torch.no_grad()
def main(gpu):
    torch.cuda.set_device(gpu)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    data = {p: [torch.tensor(x, device="cuda") for x in arrays(p)[:3]] for p in PARTS}
    for j, (m, s) in enumerate(itertools.product(MODELS + ["gruRC", "lstmRC"], SEEDS)):
        if j % 2 != gpu:
            continue
        file = WORK / f"{m}{s}_fp32.npz"
        if file.exists():
            continue
        name = m.removesuffix("RC")
        rc = m != name
        net = frozen(name, s, rc, "cuda")
        out = defaultdict(list)
        for part, arr in data.items():
            for i in range(0, len(arr[0]), 256):
                h, y, u = [t[i : i + 256] for t in arr]
                rep, path = extract(net, name, rc, h, y, u)
                if not i:
                    torch.testing.assert_close(path, net(h, u, y), atol=2e-4, rtol=1e-4)
                for key, t in rep.items():
                    out[key].append(t.cpu().numpy())
        np.savez(file, **{k: np.concatenate(v) for k, v in out.items()})
        print(m, s, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
