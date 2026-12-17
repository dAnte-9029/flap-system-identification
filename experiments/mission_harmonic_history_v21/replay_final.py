"""Independent final decoder reconstruction with closed-form GRU and complex propagation."""
from network import *
import torch.nn.functional as F


@torch.inference_mode()
def independent(ref, x):
    m = ref.net
    h, t, o = encode(ref, x)
    b = m.base(h, t)
    # HistorySkip has no angular or attitude output. Recover the TCN projection
    # by subtracting the analytically reconstructed skip.
    origin = h[:, -1:, :8]
    taps = (h[:, m.base.history_indices] * m.base.mask).flatten(1)
    skip = m.base.readout(torch.cat([taps[:, None].expand(-1, 50, -1), taps[:, None] * m.base.lead], 2))
    proj = b - origin - F.pad(skip, (2, 3))
    l = torch.cat([b, proj, t], 2)[:, :24]
    z0 = m.init(h.flatten(1)).tanh()[:, None]
    ir, iz, ih = F.linear(l, m.cell.weight_ih_l0, m.cell.bias_ih_l0).chunk(3, -1)
    hr, hz, hh = F.linear(z0, m.cell.weight_hh_l0, m.cell.bias_hh_l0).chunk(3, -1)
    reset = (ir + hr).sigmoid()
    update = (iz + hz).sigmoid()
    hidden = (1 - update) * (ih + reset * hh).tanh() + update * z0
    feat = torch.cat([h[:, :, :8].reshape(len(h), 1, -1).expand(-1, 24, -1), b[:, :24], hidden], 2)
    direct = torch.stack([F.linear(feat[:, j], m.weight[j], m.bias[j]) for j in range(24)], 1)
    y = h[:, 10:, [0, 1, 4, 5, 6, 7]].double().flip(1)
    order = torch.arange(1, 5, dtype=torch.float64)
    angle = o[:, 1:2].double() * 0.04 * np.pi * order
    coef = (
        torch.exp(1j * angle[:, :, None] * torch.arange(16))
        @ (y - y.mean(1, keepdim=True)).to(torch.complex128)
        / 16
    )
    # Advance with a scalar recurrence, not the archived matrix kernel.
    freq = o[:, 1].double()
    phase = torch.zeros_like(freq)
    clock = []
    pole = ref.free[0]
    for j in range(24):
        u = x[2][:, 26 + j - ref.delay, 2].double()
        nxt = pole * freq + (1 - pole) * (ref.bias + ref.gain * u)
        phase = phase + 0.02 * np.pi * (freq + nxt)
        clock.append(phase)
        freq = nxt
    rot = torch.exp(1j * torch.stack(clock, 1)[:, :, None] * order)
    wave = rot[..., None] * coef[:, None]
    pair = torch.cat([wave.real, wave.imag], 2).flatten(2).float()
    direct[:, :, 5:7] += m.read(torch.cat([pair, l], 2))
    gate = torch.tensor([1 if i <= 10 else (25 - i) ** 2 * (2 * i - 5) / 3375 for i in range(1, 25)])
    b[:, :24] += gate[None, :, None] * direct
    return b * ref.ys + ref.ym


def main():
    rows = []
    for f in (None, 0, 1, 2):
        d = Data("dev" if f is None else "train")
        ii = np.arange(len(d.r)) if f is None else np.flatnonzero(d.r.fold == f)
        for s in SEEDS:
            m = restore("M14M10_T3", s, f)
            x = raw(d, ii[::73], "cpu")
            a = independent(m, x)
            with torch.no_grad():
                b = physical(m, x)
            torch.testing.assert_close(a, b, atol=3e-5, rtol=1e-5)
            rows.append([s, f, len(a), float((a - b).abs().max())])
    pd.DataFrame(rows, columns=["seed", "fold", "n", "max_abs"]).to_csv("decoder_check.csv", index=False)


if __name__ == "__main__":
    main()
