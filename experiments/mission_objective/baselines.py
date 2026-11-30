"""Causal dilated TCN and masked Transformer over planned controls and origin context."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class CausalBlock(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.pad=2*dilation
        self.conv=nn.Conv1d(width,width,3,dilation=dilation)
        self.mix=nn.Conv1d(width,width,1)
        self.norm=nn.LayerNorm(width)

    def forward(self,x):
        y=self.conv(F.pad(x,(self.pad,0)))
        return self.norm((x+self.mix(F.gelu(y))).transpose(1,2)).transpose(1,2)


class SequenceBaseline(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.enc=nn.GRU(13,16,batch_first=True)
        self.is_tcn=model.startswith('TCN')
        width=32
        self.project=nn.Linear(24+3,width)
        if self.is_tcn:
            self.layers=nn.Sequential(*(CausalBlock(width,d) for d in (1,2,4,8,16)))
        else:
            self.layers=nn.Sequential(*(nn.TransformerEncoderLayer(width,4,64,dropout=0,
                activation='gelu',batch_first=True) for _ in range(2)))
            t=torch.arange(50)[:,None]
            omega=torch.exp(-math.log(10000)*torch.arange(0,width,2)/width)
            self.register_buffer('position',torch.stack(((t*omega).sin(),(t*omega).cos()),-1).flatten(1))
            self.register_buffer('mask',torch.ones(50,50,dtype=torch.bool).triu(1))
        self.output=nn.Linear(width,8)
        self.phase=nn.Linear(4,width,bias=False) if model.endswith('phase') else None
        if self.phase is not None:
            nn.init.zeros_(self.phase.weight)

    def forward(self,h,tape):
        y0=h[:,-1,:8]
        ctx=torch.cat((y0,self.enc(h)[1][0]),dim=-1)
        tokens=self.project(torch.cat((ctx[:,None].expand(-1,tape.shape[1],-1),tape[:,:,:3]),dim=-1))
        if self.phase is not None:
            tokens=tokens+self.phase(tape[:,:,3:])
        if self.is_tcn:
            tokens=self.layers(tokens.transpose(1,2)).transpose(1,2)
        else:
            tokens=tokens+self.position
            for layer in self.layers:
                tokens=layer(tokens,src_mask=self.mask,is_causal=True)
        return y0[:,None]+self.output(tokens)


if __name__=='__main__':
    from engine import make, v7
    torch.set_num_threads(1)
    (train,_),s=v7.prior.load_split('cpu')
    h=train['x'][:8,:26]
    u=train['future'][:8]
    o=train['origin_phase_hz'][:8]
    clock=v7.prior.PhaseClock(s)
    with torch.inference_mode():
        for model in ('TCN','TCNphase','Transformer','Transformerphase'):
            net=make(model).eval()
            if net.phase is not None:
                net.phase.weight.normal_(std=.3)
            def output(plan):
                tape=torch.cat((plan,clock(h,plan,o)),-1) if net.phase is not None else plan
                return net(h,tape)
            base=output(u)
            for k in (1,10,31,49):
                v=u.clone()
                v[:,k:]+=1.75
                perturbed=output(v)
                torch.testing.assert_close(base[:,:k],perturbed[:,:k],atol=3e-6,rtol=2e-6)
                assert (base[:,k:]-perturbed[:,k:]).abs().max()>1e-6
            print(model,'causal checks passed')
