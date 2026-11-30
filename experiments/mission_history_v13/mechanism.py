"""Causal multiscale attitude/rate closure in physical units."""
import torch
from torch import nn
from train_history import HistoryModel

class AngularModel(HistoryModel):
    def __init__(self,name,stats):
        super().__init__('full')
        self.with_history = name != 'Bonly'
        self.physical = name != 'Bcapacity'
        if not self.with_history: del self.readout
        self.angular = nn.Linear(6,3)
        nn.init.zeros_(self.angular.weight)
        nn.init.zeros_(self.angular.bias)
        self.register_buffer('mean',torch.tensor(stats['ym'],dtype=torch.float32))
        self.register_buffer('scale',torch.tensor(stats['ys'],dtype=torch.float32))
        end=torch.arange(1,51)
        for width in (5,25):
            self.register_buffer(f'start{width}',(end-width).clamp_min(0))
            self.register_buffer(f'duration{width}',.02*end.clamp_max(width)[:,None])

    def forward(self,h,tape):
        pred=super().forward(h,tape) if self.with_history else self.base(h,tape)
        path=torch.cat([h[:,-1:,:8],pred],1)*self.scale+self.mean
        angles=path[:,:,:2]
        phi,theta=angles.unbind(-1)
        p,q,r=path[:,:,5:].unbind(-1)
        c,s=phi.cos(),phi.sin()
        if self.physical:
            rates=torch.stack([p+(q*s+r*c)*theta.tan(),q*c-r*s],-1)
        else:
            rates=path[:,:,5:]
        integral=torch.cat([torch.zeros_like(rates[:,:1]),(.01*(rates[:,1:]+rates[:,:-1])).cumsum(1)],1)
        features=[]
        for width in (5,25):
            ix=getattr(self,f'start{width}')
            dt=getattr(self,f'duration{width}')
            block=(integral[:,1:]-integral.index_select(1,ix))/dt
            if self.physical:
                diff=angles[:,1:]-angles.index_select(1,ix)
                dphi,dtheta=(torch.atan2(diff.sin(),diff.cos())/dt-block).unbind(-1)
                ct=theta[:,1:].cos()
                side=dphi*ct*theta[:,1:].sin()
                block=torch.stack([dphi*ct.square(),side*s[:,1:]+dtheta*c[:,1:],side*c[:,1:]-dtheta*s[:,1:]],-1)
            features.append(block/self.scale[5:])
        correction=self.angular(torch.cat(features,-1))
        return torch.cat([pred[:,:,:5],pred[:,:,5:]+correction],-1)
