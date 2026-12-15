"""Focused checks for the completed E17 path and partial projection indexing."""
import pytest
from models13 import *
from diagnostics13 import harmonics


@pytest.mark.parametrize("network", R)
def test_branch_does_not_write_recurrent_state(network, monkeypatch):
    torch.manual_seed(43)
    net = construct(network, 'Separate', 43, torch.zeros(16), torch.ones(16))
    nn.init.normal_(net.branch.out.weight)
    history = torch.randn(4, 21, 16)
    commands = torch.randn(4, 20, 4)
    old_step = net.encoder.step
    returned, seen = [], []

    def tensors(memory):
        return memory if isinstance(memory, tuple) else (memory,)

    def step(x, memory):
        if returned:
            for a, b in zip(tensors(memory), returned[-1], strict=True):
                assert torch.equal(a, b)
        h, updated = old_step(x, memory)
        returned.append(tuple(t.clone() for t in tensors(updated)))
        seen.append((x, h))
        return h, updated

    monkeypatch.setattr(net.encoder, 'step', step)
    out = net(history, commands, history[:, -1, :6])
    for k, (x, h) in enumerate(seen):
        torch.testing.assert_close(x, torch.cat([out[:, k], commands[:, k]], 1))
        values = []
        for j, lag in enumerate((1, 4, 8, 16)):
            if lag <= k:
                record = seen[k-lag][0]
                code = torch.eye(12)[j]
                values.append(F.silu(net.branch.ab(torch.cat([record, h], 1)) + code))
        z = h if not values else h + net.branch.out(torch.stack(values).mean(0))
        torch.testing.assert_close(out[:, k+1], x[:, :6] + .1 * net.increment(z))


def test_partial_coefficient_offset(tmp_path, monkeypatch):
    import diagnostics13
    monkeypatch.setattr(diagnostics13, 'LOCAL', tmp_path)
    base = tmp_path / DEV
    base.mkdir()
    keys = pd.DataFrame(dict(flight=['a']*4, window=[1,1,2,2], cycle=[1,2]*2, channel=list('vvww')))
    keys.to_parquet(base/'sample_keys.parquet')
    coeff = np.zeros((4,3,2,4,3))
    coeff[:,:,0,:,:] = np.array([2,30,4,5])[:,None]
    np.save(base/'sample_coeff.npy', coeff)
    scores = harmonics('sample', ['first','second'], offset=1)
    assert scores.truth.eq(2).all()
    assert scores.mae.tolist() == [2.,3.,2.,3.]
