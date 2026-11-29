"""Round-seven models. All controls and physical coordinates use the inherited normalization."""
import os
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
import yaml

HERE = Path(__file__).resolve().parent
V6 = HERE.parent/'mission_phase_augmented'
sys.path.insert(0,str(V6))
import models as prior
from eval_phase import AXES, VECTOR

CFG = yaml.safe_load((HERE/'research.yaml').read_text())
OUT = Path(os.environ.get('MISSION_V7_OUT',HERE)).resolve()
WEIGHTS, RESULT = OUT/'weights', OUT/'results'
BASELINES = ('GRU','GRUphase')
ANGULAR = ('AngLinear','AngTanh')
MODELS = ('M5','M6','M7',*BASELINES,'M6vel2',*ANGULAR)
STEPS = range(CFG['interval'],CFG['steps']+1,CFG['interval'])


class OutputPhase(prior.Model):
    def __init__(self):
        super().__init__('koopman',CFG['encoder_hidden'])
        self.phase_output = nn.Linear(4,8,bias=False)
        nn.init.zeros_(self.phase_output.weight)

    def forward(self, history, tape):
        internal = super().forward(history,tape[:,:,:3])
        y = internal[:,:,:8]+self.phase_output(tape[:,:,3:])
        return torch.cat((y,internal[:,:,8:]),dim=-1)


class GRUForecast(nn.Module):
    """Sequence-to-sequence GRU, with origin context at every decoder step."""
    def __init__(self, phase):
        super().__init__()
        h, width = CFG['encoder_hidden'], CFG['baseline_gru_width']
        self.enc = nn.GRU(13,h,batch_first=True)
        self.init_state = nn.Linear(8+h,width)
        self.decoder = nn.GRU(8+h+3,width,batch_first=True)
        self.output = nn.Linear(width,8)
        if phase:
            original = self.decoder
            self.decoder = nn.GRU(original.input_size+4,width,batch_first=True)
            with torch.no_grad():
                for name,p in original.named_parameters():
                    dest = getattr(self.decoder,name)
                    if name=='weight_ih_l0':
                        dest.zero_()
                        dest[:,:original.input_size].copy_(p)
                    else:
                        dest.copy_(p)

    def forward(self,history,tape):
        y0 = history[:,-1,:8]
        context = torch.cat((y0,self.enc(history)[1][0]),dim=1)
        data = torch.cat((context[:,None].expand(-1,tape.size(1),-1),tape),dim=-1)
        h,_ = self.decoder(data,self.init_state(context).tanh().unsqueeze(0))
        return y0[:,None]+self.output(h)


class AngularResidual(nn.Module):
    """Rank-eight residual injected into p/q/r before the next full state transition."""
    def __init__(self,nonlinear):
        super().__init__()
        self.base=prior.make('M5')
        self.down=nn.Linear(31,8)
        self.up=nn.Linear(8,3,bias=False)
        nn.init.zeros_(self.up.weight)
        self.nonlinear=nonlinear

    def encode(self,x):
        return self.base.encode(x)

    def forward(self,h,tape):
        z=torch.cat((h[:,-1,:8],self.encode(h)),dim=1)
        a=torch.eye(24,device=z.device,dtype=z.dtype)+self.base.drift.weight
        forcing=self.base.input(tape)+self.base.drift.bias
        external=F.linear(tape,self.down.weight[:,24:],self.down.bias)
        states=[]
        for u,v in zip(forcing.unbind(1),external.unbind(1)):
            code=F.linear(z,self.down.weight[:,:24])+v
            update=self.up(code.tanh() if self.nonlinear else code)
            z=F.linear(z,a)+u+F.pad(update,(5,16))
            states.append(z)
        return torch.stack(states,1)


def make(model):
    if model in ANGULAR:
        return AngularResidual(model=='AngTanh')
    if model=='M7':
        return OutputPhase()
    if model in BASELINES:
        return GRUForecast(phase=model=='GRUphase')
    if model not in MODELS:
        raise ValueError(model)
    return prior.make('M6' if model=='M6vel2' else model)


def plan(model,bundle,clock):
    if model=='GRU':
        return bundle['future']
    xi = clock(bundle['x'][:,:26],bundle['future'],bundle['origin_phase_hz'])
    return torch.cat((bundle['future'],xi),dim=-1)


def path(model,seed,step):
    return WEIGHTS/f'{model}_{seed}_{step}.pt'


def restore(model,seed,step,stats=None):
    ck = torch.load(path(model,seed,step),map_location='cpu',weights_only=True)
    assert (ck['kind'],ck['seed'],ck['step'])==(model,seed,step)
    if stats is None:
        stats=ck['stats']
    for x,y in zip(ck['stats'],stats):
        torch.testing.assert_close(x,y.cpu(),atol=2e-5,rtol=2e-5)
    net=make(model).eval()
    net.load_state_dict(ck['network'])
    return net,ck


class Forecast(torch.nn.Module):
    def __init__(self,model,net,stats):
        super().__init__()
        self.net=net
        self.clock=prior.PhaseClock(stats) if model!='GRU' else None
        self.register_buffer('mean',stats[0].detach().clone())
        self.register_buffer('scale',stats[1].detach().clone())

    def forward(self,h,u,o):
        if self.clock is not None:
            u=torch.cat((u,self.clock(h,u,o)),dim=-1)
        return self.net(h,u)[:,:,:8]*self.scale+self.mean


def load_predictor(model,seed,step):
    net,ck=restore(model,seed,step)
    return Forecast(model,net,ck['stats']).eval(),ck['stats']
