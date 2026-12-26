"""Read only reviewed symbols from the fixed BSD revision. No package initialization."""
import ast
from pathlib import Path
import subprocess

import torch
from torch import nn

from models import Subnet, rk4

REV = "3851ebda19144c658e0efc9beed25d3c916ed8d5"


def symbols():
    scope = dict(torch=torch, nn=nn)
    for file in ("networks", "models"):
        raw = subprocess.check_output(["git", "-C", str(Path.home()/"reproduction/deepSI"),
                                       "show", f"{REV}:deepSI/{file}.py"])
        selected = []
        for node in ast.parse(raw).body:
            if getattr(node, "name", "") in ("MLP_res_net", "rk4_integrator"):
                selected.append(node)
            if getattr(node, "name", "") in ("SUBNET", "SUBNET_CT"):
                node.body = [m for m in node.body if getattr(m, "name", "") == "forward"]
                selected.append(node)
        exec(compile(ast.Module(selected, []), file, "exec"), scope)
    return scope


def official(ct, close):
    src = symbols()
    cls = src["SUBNET_CT" if ct else "SUBNET"]
    original = cls()
    original.feedthrough = False
    ours = Subnet(ct, past=20, nu=3, ny=6, extra=0)
    for key, shape in zip(("encoder", "f", "h"), ((180, 10), (13, 10), (10, 6))):
        block = src["MLP_res_net"](*shape)
        own = getattr(ours, key)
        block.net_res.load_state_dict(own.linear.state_dict())
        block.net_nonlin.load_state_dict(own.path.state_dict())
        setattr(original, "f_CT" if ct and key == "f" else key, block)
    past = (torch.randn(2, 20, 3), torch.randn(2, 20, 6))
    commands = torch.randn(2, 50, 3)
    x = ours.encoder(*past)
    dt = torch.full((2,), .02)
    original.integrator = src["rk4_integrator"]
    old = original(*past, commands, *([dt] if ct else []))
    first = close(old[:, 0], ours.h(x))
    now = ours.rollout(x, commands)
    for u in commands.unbind(1):
        x = original.integrator(original.f_CT, x, u, dt) if ct else original.f(x, u)
    shifted = torch.cat((old[:, 1:], original.h(x)[:, None]), 1)
    return dict(first=first, aligned=close(now, shifted), unshifted=float((old-now).abs().max()))


def integrator(close):
    def integrate(field, initial, u, **kw):
        x = initial
        result = []
        for value in u.unbind(1):
            x = rk4(field, x, value, **kw)
            result.append(x)
        return torch.stack(result, 1)

    u = torch.ones(1, 50, 1, dtype=torch.double)
    x = u[:, 0].clone()
    constant = close(integrate(lambda z, a: a, x, u), 1+.02*u.cumsum(1))
    decay = integrate(lambda z, a: -2*z, x, u)
    poly = sum((-.04)**i/f for i, f in enumerate([1, 1, 2, 6, 24]))
    err = close(decay, poly**u.cumsum(1))
    truncation = float((decay-(-.04*u.cumsum(1)).exp()).abs().max())
    u[:, :24] = 0
    u[:, -1] = 3
    seen = []

    def field(z, a):
        seen.append(a)
        return a

    step = close(integrate(field, x, u, tau=.5), 1+.04*u.cumsum(1))
    close(torch.stack(seen, 1), u.repeat_interleave(4, 1))
    return dict(constant=constant, polynomial=err, truncation=truncation,
                step_tau_half=step, calls=len(seen))
