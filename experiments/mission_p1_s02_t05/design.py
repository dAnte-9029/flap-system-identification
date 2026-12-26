import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import common as br
from common import t, score, digest, stream

D = Path(__file__).resolve().parent
old = Path('outputs/mission-p1-s02-t04')
O = Path('outputs/mission-p1-s02-t05')
C = json.loads((D/'config.json').read_text())
names = list(C['widths'])
members = [(n,f,s) for f in range(3) for s in C['seeds'] for n in names]


def scales(coef):
    trend = coef[:,:2]
    pair = coef[:,2:].reshape(-1,2,2,8)
    return dict(mean=trend.mean(0).tolist(), sd=trend.std(0).clip(1e-6).tolist(),
                rms=np.sqrt((pair**2).mean((0,2))).clip(1e-6).tolist())


def features(n,y,u,p,c,device='cpu',direct=False,clock=False,coef=None,rotation=None):
    x,m = br.features(y,u,p,c,clock,device)
    if direct != clock:
        m[:,:, :3] = br.features(y,u,p,c,direct,device)[1][:,:,:3]
    if n.startswith('BR-') or n=='BR':
        return x,m
    if coef is None:
        coef = t.history(y[:,:25],p[:,:25])[0]
    a = c['extra']
    parts = []
    if n!='BRH':
        l = (coef[:,:2]-a['mean'])/a['sd']
        parts.append(np.broadcast_to(l.reshape(len(y),1,16),(len(y),50,16)))
    if n!='BRL':
        pair = coef[:,2:].reshape(-1,2,2,8)/np.array(a['rms'])[:,None,:]
        if n=='J-static':
            h = np.broadcast_to(pair.reshape(len(y),1,32),(len(y),50,32))
        else:
            # T02 marks contain unscaled cos and sin. Form the second harmonic.
            marks = m if rotation is None else br.features(y,u,p,c,rotation,device)[1]
            co,si = marks[:,26:,3:5].unbind(-1)
            cos = torch.stack((co,co.square()-si.square()),2).unsqueeze(-1)
            sin = torch.stack((si,2*co*si),2).unsqueeze(-1)
            v,w = torch.as_tensor(pair,dtype=x.dtype,device=device)[:,None].unbind(3)
            products = (v*cos,w*sin,w*cos,v*sin) if n=='G' else (v*cos+w*sin,w*cos-v*sin)
            h = torch.stack(products,3).flatten(2)
        parts.append(h)
    return x,m,torch.cat([z if torch.is_tensor(z) else torch.tensor(z,dtype=x.dtype,device=device)
                          for z in parts],2)


class Readout(br.BR):
    def __init__(self,n):
        super().__init__()
        self.initial = digest(torch.cat([q.detach().flatten() for q in self.parameters()]).numpy())
        width,read = C['widths'].get(n,(56,64))
        if width!=56:
            self.h = nn.Linear(364,width)
            self.r = nn.Linear(width,width)
        if read!=64:
            self.out = nn.Sequential(nn.Linear(width+23,read),nn.GELU(),nn.Linear(read,6))
        self.additive = n in ('Add','Add-xy')
        if self.additive:
            self.nodes = nn.Parameter(torch.zeros(10,6,48))
            d = torch.arange(50).double()[:,None]*9/49
            self.register_buffer('interp',(1-(d-torch.arange(10)).abs()).clamp_min(0).float())
        elif n in ('BRL','BRH','J','J-static','G','J-127','J-xy'):
            old = self.out[0]
            layer = nn.Linear(width+23+{'BRL':16,'BRH':32,'G':80}.get(n,48),read)
            with torch.no_grad():
                layer.weight.zero_()
                layer.weight[:,:width+23].copy_(old.weight)
                layer.bias.copy_(old.bias)
            self.out[0] = layer

    def forward(self,x,m,extra=None):
        if extra is None:
            return super().forward(x,m)
        if self.additive:
            weight = (self.interp @ self.nodes.flatten(1)).view(50,6,48)
            return super().forward(x,m)+torch.einsum('bti,toi->bto',extra,weight)
        h = F.gelu(self.h(torch.cat((x,m[:,:26]),2).flatten(1)))
        h = h+F.gelu(self.r(h))
        u = m[:,26:]
        a = F.gelu(self.z(u)).transpose(1,2)
        for b in self.blocks:
            a = a+F.gelu(b(F.pad(a,(2*b.dilation[0],0))))
        raw = torch.stack([b(x[:,:,i+2]) for i,b in enumerate(self.direct)],2)
        y = self.out(torch.cat((h[:,None].expand(-1,50,-1),a.transpose(1,2),u,
                                self.time.expand(len(x),-1,-1),extra),2))
        return y+raw+x[:,25:,2:]


def model(n,s):
    torch.manual_seed(s)
    net = Readout(n)
    assert sum(p.numel() for p in net.parameters())==C['params'][n]
    return net


def objective(n,e):
    sq = e.square()
    axis = sq.mean((0,1))/6
    if n=='BR-time':
        axis = sum(a.mean((0,1)) for a in sq.split([10,15,25],1))/18
    elif n in ('BR-xy','J-xy','Add-xy'):
        axis = torch.cat((axis[:2]*4,axis[2:]))/2
    elif n=='BR-mean':
        axis = axis*(2/3)+F.pad(e[:,25:,:2].mean(1).square().mean(0)/6,(0,4))
    else:
        return sq.mean(),axis
    return axis.sum(),axis
