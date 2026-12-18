from model23 import *
import math


def check(model, random):
    torch.manual_seed(23)
    if random:
        with torch.no_grad():
            model.weight.normal_(std=0.05)
            model.bias.normal_()
    B = model.B
    exact = torch.tensor(
        [
            [math.comb(3, j) * (k / 25) ** j * (1 - k / 25) ** (3 - j) for j in range(4)]
            for k in range(1, 25)
        ],
        dtype=torch.float64,
    )
    err = (B - exact).abs().max().item()
    unity = (B.sum(1) - 1).abs().max().item()
    assert (
        not B.requires_grad
        and B.min() >= 0
        and torch.linalg.matrix_rank(B) == 4
        and unity < 2e-7
        and err < 5e-8
    )
    x = torch.randn(8, 24, 248, requires_grad=True)
    a, b = model.weight, model.bias
    assert a.count_nonzero() and b.count_nonzero()
    y = model.affine(x)
    v = torch.randn_like(y)
    g = torch.autograd.grad(y, (x, a, b), v)
    z = sum(
        nn.functional.linear(x.double(), a[j].double(), b[j].double()) * exact[None, :, j, None]
        for j in range(4)
    )
    h = torch.autograd.grad(z, (x, a, b), v.double())
    offset = (model.affine(torch.zeros_like(x)) - exact @ b.double()).abs().max().item()
    dif = [(y - z).abs().max().item(), offset, *[(u - w).abs().max().item() for u, w in zip(g, h)]]
    assert max(dif) < 3e-5, dif
    return [err, unity, *dif]


if __name__ == "__main__":
    rows = [["random", 0, *check(Shared("WD4", 17, 4), True)]]
    if "trained" in sys.argv:
        for n in templates:
            for s in SEEDS:
                rows.append([n, s, *check(restore(n, s).net, False)])
        pd.DataFrame(rows, columns="model seed B unity output offset dx dA db".split()).to_csv(
            "basis.csv", index=False
        )
    print(rows)
