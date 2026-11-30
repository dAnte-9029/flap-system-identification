"""Inference-only velocity adapter. Inputs use the archived physical history contract."""
from archive import ROOT,load_net
import torch
from torch import nn
import numpy as np

class VelocityAdapter(nn.Module):
    def __init__(self,seed,level='R4'):
        super().__init__()
        assert level in ('R3','R4')
        self.base=load_net('P0',seed)
        self.level=level
        with np.load(ROOT/'weights/Rlinear_all.npz') as w:
            slope=w[level][:,2:5]
            for name,v in dict(slope=slope,xm=w['xm'][:len(slope)],xs=w['xs'][:len(slope)],
                               ym=w['ym'][2:5],ys=w['ys'][2:5]).items():
                self.register_buffer(name,torch.tensor(v))
        self.register_buffer('time',torch.arange(1,51,dtype=torch.float32).reshape(1,50,1))

    def forward(self,y,head,u,origin,extra):
        p=self.base(y,head,u,origin,extra)
        t=(self.time/50).expand(len(y),-1,-1)
        hist=torch.cat([y[:,[0,10,20,24]].flatten(1),y.mean(1),y.std(1,unbiased=False),
                        u[:,[0,12,25]].flatten(1),head[:,[0,12,25]].flatten(1)],dim=1)
        z=[t,t*t,t**3,p,y[:,-1:].expand(-1,50,-1),hist[:,None].expand(-1,50,-1)]
        if self.level=='R4':
            plan=u[:,26:]
            z.extend([plan,plan.cumsum(1)/self.time,plan-u[:,25:26]])
        delta=((torch.cat(z,dim=-1)-self.xm)/self.xs)@self.slope*self.ys+self.ym
        return torch.cat([p[:,:,:2],p[:,:,2:5]+delta,p[:,:,5:]],dim=-1)
