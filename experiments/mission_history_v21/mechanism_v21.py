"""V21 source-specific interventions on the V20 normalized predictor."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
V20 = OUT.parent / 'mission_final_v20'
sys.path.insert(0, str(V20))
from final_model import FinalModel, v16


class TemporalEncoder(nn.Module):
    """Four causal convolutions cover 31 samples, with ten hidden channels."""
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Conv1d(i, 10, 3, dilation=d)
                                    for i, d in zip((13, 10, 10, 10), (1, 2, 4, 8)))
        self.output = nn.Linear(10, 16)

    def forward(self, history):
        x = history.transpose(1, 2)
        for layer in self.layers:
            x = F.gelu(layer(F.pad(x, (2 * layer.dilation[0], 0))))
        return self.output(x[:, :, -1])


class FactorEncoder(nn.Module):
    """Each channel sees all times; joint mixing preserves cross-channel interactions."""
    def __init__(self):
        super().__init__()
        self.time = nn.Linear(26, 6)
        self.mix = nn.Linear(13 * 6, 16)

    def forward(self, history):
        return self.mix(F.gelu(self.time(history.transpose(1, 2))).flatten(1))


class Mechanism(FinalModel):
    def __init__(self, arm, seed):
        enc, modules, *intervention = arm.split('-')
        super().__init__('Full', seed)
        self.modules_used = modules
        self.variant = intervention[0] if intervention else 'original'
        self.encoder = enc
        if enc != 'GRU':
            self.base.base.enc = {'TCN': TemporalEncoder, 'MLP': FactorEncoder}[enc]()
        if 'B' not in modules:
            del self.head
        if 'A' not in modules:
            del self.base.readout
        if 'C' not in modules:
            self.base.base.phase.requires_grad_(False)
        if self.variant in ('a100', 'a300', 'origin'):
            indices = {'a100': [20,22,23,24], 'a300': [10,15,20,24], 'origin': [25]*4}
            self.base.history_indices.copy_(torch.tensor(indices[self.variant]))
        if self.variant == 'velocity':
            self.base.mask.zero_()
            self.base.mask[2:5] = 1
        if self.variant in ('ctxinit', 'ctxonly', 'cap'):
            self.head.initial = nn.Linear(16, 32)
        if self.variant == 'cap':
            # Reallocate dense weights and flattened-history projection to a local MLP.
            # Inputs are context, pre-skip prediction, TCN projection, and plan.
            self.condition = nn.Sequential(nn.Linear(39, 374), nn.Tanh(), nn.Linear(374,32))
            self.head.weight = nn.Parameter(torch.zeros(10, 8, 40))

    def parts(self, h, tape):
        if 'C' not in self.modules_used:
            tape = torch.cat((tape[:,:,:3], torch.zeros_like(tape[:,:,3:])), -1)
        t = self.base.base
        ctx = t.enc(h)[1][0] if self.encoder == 'GRU' else t.enc(h)
        origin = h[:,-1,:8]
        features = torch.cat((origin, ctx), -1)[:,None].expand(-1,50,-1)
        token = t.project(torch.cat((features, tape[:,:,:3]), -1)) + t.phase(tape[:,:,3:])
        projected = t.output(t.layers(token.transpose(1,2)).transpose(1,2))
        raw = origin[:,None] + projected
        pred = raw
        if 'A' in self.modules_used:
            z = (h.index_select(1,self.base.history_indices) * self.base.mask).flatten(1)
            if self.variant == 'acontext':
                # Fixed 52-column interface, only 16 independent coordinates.
                z = ctx.repeat(1,4)[:,:52]
            z = z[:,None].expand(-1,50,-1)
            skip = self.base.readout(torch.cat((z, z*self.base.lead), -1))
            pred = torch.cat((raw[:,:,:2],raw[:,:,2:5]+skip,raw[:,:,5:]), -1)
        if 'B' not in self.modules_used:
            return pred, None, raw
        local_pred = raw if self.variant == 'cap' else pred
        local = torch.cat((local_pred[:,:10], projected[:,:10], tape[:,:10]), -1)
        head = self.head
        start = ctx if self.variant in ('ctxinit','ctxonly','cap') else h.flatten(1)
        start = head.initial(start).tanh()[:,None].expand(-1,10,-1)
        state = head.cell(local.reshape(-1,1,23), start.reshape(1,-1,32).contiguous())[0].reshape(-1,10,32)
        inputs = [local_pred[:,:10],state]
        if self.variant == 'cap':
            cond = torch.cat((ctx[:,None].expand(-1,10,-1),local),-1)
            inputs[-1] = state + self.condition(cond)
        else:
            motion = h[:,:,:8]
            count = {'nodense':0,'ctxonly':0,'b100':6,'b200':11}.get(self.variant,26)
            if count != 26:
                motion = torch.cat((torch.zeros_like(motion[:,:26-count]),motion[:,26-count:]),1)
            inputs.insert(0,motion.flatten(1)[:,None].expand(-1,10,-1))
        corr = head.gate*(torch.einsum('bkd,kod->bko',torch.cat(inputs,-1),head.weight)+head.bias)
        return pred, corr, raw

    def forward(self,h,tape):
        pred,corr,_ = self.parts(h,tape)
        if corr is None:
            return pred
        if self.training:
            return torch.cat((pred[:,:10]+corr,pred[:,10:]),1)
        tail = corr[:,-1:]*corr.new_tensor([.896,.648,.352,.104])[None,:,None]
        return torch.cat((pred[:,:10]+corr,pred[:,10:14]+tail,pred[:,14:]),1)
