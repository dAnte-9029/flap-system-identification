"""Control-prefix TCN driving a history-initialized latent motion state."""
from pathlib import Path
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'mission_angular_v16'))
import v16


class MotionBody(nn.Module):
    def __init__(self, temporal, propagate):
        super().__init__()
        self.temporal = temporal
        self.initial = nn.Linear(26 * 13, 32)
        self.transition = nn.GRU(32, 32, batch_first=True)
        self.propagate = propagate

    def forward(self, history, tape):
        base = self.temporal
        origin = history[:, -1, :8]
        context = torch.cat([origin, base.enc(history)[1][0]], dim=-1)
        prefix = base.project(torch.cat([context[:, None].expand(-1,tape.size(1),-1),tape[:, :, :3]], dim=-1))
        prefix = prefix + base.phase(tape[:, :, 3:])
        forcing = base.layers(prefix.transpose(1,2)).transpose(1,2).contiguous()
        initial = self.initial(history.flatten(1)).tanh()
        if self.propagate:
            latent, _ = self.transition(forcing, initial.unsqueeze(0))
        else:
            # Reset before every transition. The TCN still sees its full causal prefix.
            batch, steps, width = forcing.shape
            reset = initial[:,None].expand(-1,steps,-1).reshape(1,batch*steps,width).contiguous()
            latent,_ = self.transition(forcing.reshape(batch*steps,1,width), reset)
            latent = latent.reshape(batch,steps,width)
        return origin[:,None] + base.output(forcing + latent)


class HorizontalRate(nn.Module):
    """Predict the interval-mean horizontal acceleration in the fixed origin frame."""
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.register_buffer('seconds', .02 * torch.arange(1, 51).reshape(1, 50, 1))

    def forward(self, history, tape):
        raw = self.backbone(history, tape)
        origin = history[:, -1:, 2:4]
        horizontal = origin + self.seconds * (raw[:, :, 2:4] - origin)
        return torch.cat([raw[:, :, :2], horizontal, raw[:, :, 4:]], dim=-1)


def network(name, seed):
    assert name in ('propagation', 'direct', 'rate_propagation', 'rate_direct')
    torch.manual_seed(seed)
    net = v16.build(v16.AB_PHASE)
    net.baseline.base = MotionBody(net.baseline.base, name.endswith('propagation'))
    if name.startswith('rate_'):
        net.baseline = HorizontalRate(net.baseline)
    return net


def make(name, seed, stats):
    net = network(name, seed)
    model = v16.Predictor(net, 'P2')
    for key in ('ym','ys','um','us','em','es'):
        torch.testing.assert_close(getattr(model,key), torch.tensor(stats[key], dtype=torch.float32))
    return model.cuda()
