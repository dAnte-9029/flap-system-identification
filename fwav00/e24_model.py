"""Batched causal transitions. Each state is immutable across branches."""
import torch
from torch import nn

cat = lambda *parts: torch.cat(parts, -1)


class Cell(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRUCell(11, 24)
        self.head = nn.Linear(24, 1)


class Motion(Cell):
    def __init__(self):
        super().__init__()
        self.other = nn.Sequential(
            nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 3)
        )


class Simulator:
    def __init__(self, fit, motion, heads):
        self.net, self.heads = motion, heads
        device = next(motion.parameters()).device
        self.mu, self.sd, self.bias, self.gain = [
            torch.as_tensor(a, dtype=torch.float32, device=device) for a in fit["stats"]
        ]

    def xnorm(self, x):
        return (x - self.mu[:4]) / self.sd[:4]

    def roll(self, r, x, last, prev, u, m):
        b = u[:, :1]
        d = (x[:, :1] - last[:, :1] - self.bias[0]) / self.gain[0]
        z = (u - self.mu[5:]) / self.sd[5:]
        return self.net.gru(
            cat(
                self.xnorm(x),
                d,
                z[:, :1],
                (b - x[:, :1]) / self.sd[5],
                (b - prev[:, :1]) / self.sd[5],
                z[:, 1:],
                m,
            ),
            r,
        )

    def move(self, state, u, m):
        r, x, last, prev = state
        r = self.roll(r, x, last, prev, u, m)
        phi = x[:, :1] + (self.bias[0] + self.gain[0] * self.net.head(r))
        eh = lambda v: (v[:, 1:] - self.mu[6:]) / self.sd[6:]
        z = cat(
            self.xnorm(last),
            self.xnorm(x),
            (phi - self.mu[0]) / self.sd[0],
            eh(prev),
            eh(u),
            m,
        )
        nxt = cat(phi, x[:, 1:] + (self.bias[1:4] + self.gain[1:4] * self.net.other(z)))
        return r, nxt, x, u

    def turn(self, key, state, x, nxt, u, m, warm=False):
        h, delta, y = state
        z = (u - self.mu[5:]) / self.sd[5:]
        c = z[:, :1] if warm or key != "P" else torch.zeros_like(z[:, :1])
        phi = nxt[:, :1]
        features = cat(
            self.xnorm(x),
            (phi - self.mu[0]) / self.sd[0],
            (phi - x[:, :1] - self.bias[0]) / self.gain[0],
            (delta - self.mu[4]) / self.sd[4],
            z[:, 1:],
            m,
            c,
        )
        net = self.heads[key]
        h = net.gru(features, h)
        if warm:
            return h
        delta = self.bias[4] + self.gain[4] * net.head(h)
        return h, delta, y + delta

    def init_motion(self, a, m):
        r = a.new_zeros(len(a), 24)
        for j in range(1, 5):
            r = self.roll(
                r, a[:, j, :4], a[:, j - 1, :4], a[:, j - 1, 5:], a[:, j, 5:], m
            )
        return r, a[:, 5, :4], a[:, 4, :4], a[:, 4, 5:]

    def init_turn(self, key, a, m):
        h = a.new_zeros(len(a), 24)
        for j in range(1, 6):
            delta = a[:, j, 4:5] - a[:, j - 1, 4:5]
            if j < 5:
                h = self.turn(
                    key,
                    (h, delta, None),
                    a[:, j, :4],
                    a[:, j + 1, :4],
                    a[:, j, 5:],
                    m,
                    True,
                )
        return h, delta, torch.zeros_like(delta)

    def motion(self, a, m):
        state = self.init_motion(a, m)
        path = []
        for u in a[:, 5:15, 5:].unbind(1):
            state = self.move(state, u, m)
            path.append(state[1])
        return torch.stack(path, 1)

    def heading(self, key, a, m, path):
        state = self.init_turn(key, a, m)
        x = a[:, 5, :4]
        ys = []
        for nxt, u in zip(path.unbind(1), a[:, 5:15, 5:].unbind(1)):
            state = self.turn(key, state, x, nxt, u, m)
            ys.append(state[2])
            x = nxt
        return torch.stack(ys, 1)

    def reset(self, history, mode):
        return (
            self.init_motion(history, mode),
            {k: self.init_turn(k, history, mode) for k in self.heads},
            mode,
        )

    def step(self, state, u):
        motion, turns, m = state
        new = self.move(motion, u, m)
        turns = {k: self.turn(k, s, motion[1], new[1], u, m) for k, s in turns.items()}
        outputs = {k: cat(new[1], s[2]) for k, s in turns.items()}
        return (new, turns, m), outputs, {k: valid(p) for k, p in outputs.items()}

    def rollout(self, history, mode, commands):
        state = self.reset(history, mode)
        paths = {k: [] for k in self.heads}
        for u in commands.unbind(1):
            state, out, ok = self.step(state, u)
            for k in paths:
                paths[k].append(out[k])
            if not all(v.all() for v in ok.values()):
                break
        return {k: torch.stack(p, 1) for k, p in paths.items()}


def valid(p):
    return (
        torch.isfinite(p).all(-1)
        & (p[..., 2] > 0)
        & (p[..., :2].abs() < torch.pi / 2).all(-1)
    )
