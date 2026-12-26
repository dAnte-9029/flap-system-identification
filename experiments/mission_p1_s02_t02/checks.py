import ast
import json
import subprocess
import time
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models import CFG, TCN, Subnet, Predictor, prepare
from poem import Poem, grid, fuse, rotate, advance
from reference import official, integrator

BASE = "38a563ae57704fde8c16581ed7ededcb7ffabebe"
SEED = CFG["seed"]


def close(a, b):
    tol = (1e-9, 0.) if a.dtype == torch.float64 else (1e-5, 1e-4)
    torch.testing.assert_close(a, b, atol=tol[0], rtol=tol[1])
    return float((a-b).abs().max())


def fixture(n, constant=False):
    t = np.arange(76)[None, :, None]
    b = np.arange(n)[:, None, None]
    hz = 5+.4*np.sin(.2*t+b)
    angle = (6.2+.02*np.pi*np.cumsum(hz+np.roll(hz, 1, axis=1), 1))%(2*np.pi)
    y = np.sin(angle+np.arange(8))+.01*t+.1*b
    u = np.concatenate((.01*t+.02*b, .1*np.cos(t+b), .5+.1*np.sin(.2*t+b)), 2)
    u[:, [26, 75]] += .3
    if constant:
        y[:] = .3
        u[:] = .4
        hz[:] = 5
        angle[:] = .2
    elif n > 1:
        y[-1] = 0
        u[-1] = .4
    return y, u, np.concatenate((angle, hz), 2)


def contract():
    raw = subprocess.check_output(["git", "show",
                                   BASE+":experiments/mission_p1_s02_t01/interface.py"])
    ns = dict(np=np)
    names = ("harmonics", "step", "direct_tokens")
    nodes = [x for x in ast.parse(raw).body if getattr(x, "name", "") in names]
    exec(compile(ast.Module(nodes, []), "T01", "exec"), ns)
    y, u, ph = fixture(8)
    for held in (False, True):
        steps = (ns["step"](y, u, ph, CFG["clock"], k, held, np.zeros((8, 6, 8)))
                 for k in range(50))
        pack = ns["direct_tokens"](steps)
        state, marks = prepare(y, u, ph, held)
        expected = np.concatenate((pack["command"], pack["cs"][:, :, :2],
                                   pack["hz"][:, :, None]), -1)
        np.testing.assert_allclose(pack["lead"], .02*np.arange(1, 51)[None].repeat(8, 0))
        close(marks[:, 26:], torch.tensor((expected-CFG["mark_center"])/CFG["mark_scale"],
                                          dtype=torch.float32))
        close(state[:, -1], torch.tensor(pack["origin"]/CFG["state_scale"], dtype=torch.float32))
    # 50 independent pulse positions and a known six-axis integrator.
    y, u, ph = fixture(50)
    y[:] = np.arange(76)[None, :, None]*np.arange(1, 9)
    u[:] = CFG["mark_center"][:3]
    u[:, 26:, 0] = np.eye(50)*.5
    u[:, 26:, 1] = .5
    s, m = prepare(y, u, ph)
    close(s*torch.tensor(CFG["state_scale"]), torch.tensor(y[:, :26], dtype=torch.float))
    ramp = torch.arange(1, 7, dtype=torch.float)

    class Accumulate(nn.Module):
        def forward(self, x, a):
            return x+a[:, :1]+a[:, 1:2]*ramp

    model = Subnet()
    model.f, model.h = Accumulate(), nn.Identity()
    actual = model.rollout(torch.zeros(50, 6), m[:, 26:])
    target = torch.arange(1, 51)[:, None]*ramp+torch.eye(50).cumsum(1)[:, :, None]
    close(actual, target)
    try:
        close(actual, F.pad(target[:, :-1], (0, 0, 1, 0)))
    except AssertionError:
        return dict(T01="both matched", pulses=50, rejected_shift=True)
    raise AssertionError("missing negative control")


def tcn_check():
    x = torch.randn(3, 16, 91)
    model = TCN(16, nn.BatchNorm1d).eval()

    def block(layer, z):
        res = layer.skip(z)
        for conv in layer.layers:
            pad = 4*conv.dilation[0]
            z = F.conv1d(z, conv.weight, conv.bias, padding=pad, dilation=conv.dilation)[:, :, :-pad]
        return res+z

    a = F.relu(model.first[1](block(model.first[0], x)))
    b = a+F.relu(model.middle[1](block(model.middle[0], a)))
    err = close(model.core(x, 1), block(model.last, b)[:, :, 1:])
    model.train()
    base = model.core(x, 1)
    z = x.clone()
    z[:, :, 55:] += 10
    future = float((model.core(z, 1)[:, :, :54]-base[:, :, :54]).abs().max())
    z = x.clone()
    z[1:] += 10
    batch = float((model.core(z, 1)[0]-base[0]).abs().max())
    assert min(future, batch) > 1e-4
    # Positive unit path isolates exact oldest reachable input.
    proof = TCN(16).double().eval()
    for layer in proof.modules():
        if isinstance(layer, nn.Conv1d):
            layer.weight.zero_()
            layer.weight[0, 0] = 1
            layer.bias.zero_()
    pulse = torch.zeros(1, 16, 182, dtype=torch.double)
    pulse[0, 0, 0] = 1
    end = proof.core(pulse, 0)[0, 0]
    assert end[180] > 0 and end[181] == 0
    return dict(chomp=err, BN_future=future, BN_peer=batch, rf=181)


def poem_check(device):
    starts, mask = grid(26, 24, 12)
    missed = (~mask.any(0)).nonzero().flatten().tolist()
    assert missed == [24, 25]
    offsets, mask = grid(26, 14, 4)
    assert (-offsets[:, 0]).tolist() == [0, 4, 8, 12] and mask.any(0).all()
    m = Poem(96, 96, 7, 4, 24, 12).to(device).eval()
    v = torch.randn(1, 96, 7, device=device)
    marks = torch.randn(1, 96, 4, device=device)
    out, w, phi, hist, bad = m.core(v, marks, marks, True)
    assert out.shape == v.shape and out.isfinite().all() and not bad.any()
    phase_err = close(phi, hist[:, -1:]+torch.stack([
        (row[:, :, None]*hist.diff(dim=1)).sum(1) for row in w.unbind(1)], 1).cumsum(1))
    a = torch.tensor([[3.1, 3.2, 6.25, 6.30]], dtype=torch.double)
    angle, ambiguous = fuse(a[:, None], torch.ones(1, 4, dtype=torch.bool))
    cross = close(angle, a)
    pair = torch.tensor([[[0.], [np.pi-1e-10]]], dtype=torch.double)
    zero, flag = fuse(pair, torch.ones(2, 1, dtype=torch.bool))
    assert flag.all() and zero.item() == 0
    z = torch.randn(1, 4, 12, dtype=torch.double)
    real, imag = z.chunk(2, -1)
    product = torch.complex(real, imag)*torch.exp(1j*a[:, :, None])
    rot = close(rotate(z, a), torch.cat((product.real, product.imag), -1))
    close(rotate(rotate(z, a), -a), z)
    return dict(default_missing=missed, coverage=mask.sum(0).tolist(), cancellation=bool(flag),
                native_phase=phase_err, crossing=cross, complex_rotation=rot)


def response(model):
    y, u, ph = fixture(1)
    state, marks = model.features(y, u, ph)
    altered = u.copy()
    altered[:, 26+10] += [.3, -.2, .4]
    _, both = model.features(y, altered, ph)
    direct, clock = marks.clone(), marks.clone()
    direct[:, :, :3] = both[:, :, :3]
    clock[:, :, 3:] = both[:, :, 3:]
    results = {}

    def measure(m, override):
        if isinstance(model.core, Poem):
            val, weights, phi, h, bad = model.core.core(state[:, :, 2:], m[:, :26], m[:, 26:],
                                                   True, override)
            assert not bad.any()
            close(weights.sum(2), torch.ones_like(weights[:, :, 0]))
            return val*model.scale, weights, phi
        return (model.predict((state, m)),)

    for label, m in (("pulse", both), ("direct", direct), ("clock", clock),
                     ("constant_increment", both)):
        override = None
        if label == "constant_increment":
            if not isinstance(model.core, Poem):
                continue
            override = (torch.arange(26, device=state.device)*.125)[None, :, None].expand(1, 26, 6)
        base = measure(marks, override)
        change = measure(m, override)
        for a, b in zip(base, change):
            close(a[:, :10], b[:, :10])
        diff = [(a-b).abs() for a, b in zip(base, change)]
        row = dict(axis_max=diff[0].amax((0, 1)).tolist(),
                   at_k10=diff[0][0, 10].tolist())
        if len(diff) > 1:
            row.update(weight_max=float(diff[1].max()), phase_max=diff[2].amax((0, 1)).tolist(),
                       weight_range=[float(base[1].min()), float(base[1].max())])
            if override is not None:
                close(base[2], change[2])
                close(base[0], change[0])
        results[label] = row
    for k in (0, 49):
        pulse = u.copy()
        pulse[:, 26+k] += .4
        delta = (model(y, pulse, ph)-model(y, u, ph)).abs()
        results[f"edge{k}"] = delta[0, k].tolist()
    return results


def verify(model, n, training):
    model.train(training)
    raw = fixture(n)
    y, u, phase = raw

    def run(args, held=False):
        torch.manual_seed(SEED+1)
        pred = model(*args, held=held)
        assert pred.shape == (n, 50, 6) and torch.isfinite(pred).all()
        return pred

    run(fixture(n, True))
    ref = run(raw)
    maximum = 0.
    for k in range(50):
        other = u.copy()
        other[:, 27+k:] += 17
        maximum = max(maximum, close(ref[:, :k+1], run((y, other, phase))[:, :k+1]))
    other[:, 27:] -= 13
    held = close(run(raw, True), run((y, other, phase), True))
    altered = [a.copy() for a in raw]
    altered[0][:, 26:] = 1e7
    altered[2][:, 26:] = -1e7
    sentinel = close(ref, run(altered))
    for a in altered:
        a[1:] += 9
    peer = close(ref[0], run(altered)[0]) if n > 1 else None
    run(fixture(n, True))
    reset = close(ref, run(raw))
    return dict(prefix=maximum, held=held, sentinel=sentinel, peer=peer, reset=reset)


def backward(model):
    model.train()
    torch.manual_seed(SEED+2)
    raw = fixture(8)
    state, marks = [x.requires_grad_() for x in model.features(*raw)]
    target = torch.tensor(raw[0][:, 26:, 2:], dtype=torch.float, device=state.device)
    F.mse_loss(model.predict((state, marks)), target).backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and g.isfinite().all() for g in grads)
    norms = [float(x.norm()) for x in (state.grad, marks.grad[:, 26:, :3], marks.grad[:, 26:, 3:])]
    assert min(norms) > 0 and np.isfinite(norms).all()
    return dict(nonzero=sum(bool(g.any()) for g in grads), tensors=len(grads),
                state_ref_clock=norms)


def build(name, device):
    torch.manual_seed(SEED)
    core = {"TCN": TCN, "SUBNET": Subnet, "POEM": Poem, "CT": lambda: Subnet(True)}[name]()
    return Predictor(core).to(device).eval()


def setup():
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


if __name__ == "__main__":
    setup()
    name, device = sys.argv[1:]
    t = time.perf_counter()
    torch.manual_seed(SEED)
    data = {}
    with torch.no_grad():
        if name == "TCN":
            data["native"] = tcn_check()
            data["timing"] = contract()
        elif name == "POEM":
            data["native"] = poem_check(device)
        else:
            if name == "CT":
                with open("SUBNET.json") as f:
                    assert json.load(f)["passed"]
                data["rk4"] = integrator(close)
            data["official"] = official(name == "CT", close)
        model = build(name, device)
        data["response"] = response(model)
        for n in (1, 8):
            for mode in (False, True):
                data[f"B{n}_train{mode}"] = verify(model, n, mode)
    data["gradient"] = backward(model)
    data.update(device=device, elapsed_s=time.perf_counter()-t, passed=True)
    with open(name+".json", "x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    print(name, data.get("native", data.get("official")), data["gradient"], data["elapsed_s"])
