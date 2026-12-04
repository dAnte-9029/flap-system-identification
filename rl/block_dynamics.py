"""Persistent batched interface to the verified V20 block propagation equations."""
from actions import read
from frozen import load,turn
import numpy as np
import torch

class Dynamics:
    def __init__(self,model,split,device='cuda'):
        self.m=model.to(device).eval().requires_grad_(False)
        self.device=device
        # Only history slices and issue-time clock are accessible to the environment.
        self.bank=[torch.as_tensor(np.array(x,copy=True),device=device) for x in
                   (read(split,'y')[:,:26],read(split,'head'),read(split,'u')[:,:26],read(split,'phase'))]
    def reset(self,ids):
        self.h,head,self.hist_u,self.o=[x[ids].clone() for x in self.bank]
        self.ang=torch.atan2(head[:,:,0],head[:,:,1])
        self.yaw=torch.zeros_like(self.ang[:,-1])
        self.pos=torch.zeros_like(self.h[:,-1,2:5])
    @torch.no_grad()
    def step(self,cmd):
        m=self.m;q=cmd.shape[1]
        tape=torch.cat([self.hist_u,cmd,cmd[:,-1:].expand(-1,50-q,-1)],1)
        head=torch.stack([self.ang.sin(),self.ang.cos()],-1)
        pred=m(self.h,head,tape,self.o,None)[:,:q]
        prev=torch.cat([self.h[:,-1:],pred[:,:-1]],1)
        rate=(prev[:,:,6]*prev[:,:,0].sin()+prev[:,:,7]*prev[:,:,0].cos())/prev[:,:,1].cos()
        da=.02*rate.cumsum(1)
        path=turn(pred,-self.yaw[:,None])
        yaw=self.yaw[:,None]+da
        v0=turn(self.h[:,-1:],-self.yaw[:,None])[:,:,2:5]
        pos=self.pos[:,None]+.01*(torch.cat([v0,path[:,:-1,2:5]],1)+path[:,:,2:5]).cumsum(1)
        self.pos=pos[:,-1]; self.yaw=yaw[:,-1]
        self.h=turn(torch.cat([self.h,pred],1)[:,-26:],da[:,-1:])
        self.ang=torch.cat([self.ang,da],1)[:,-26:]-da[:,-1:]
        self.hist_u=tape[:,q:q+26]
        dem=tape[:,26-m.delay:26-m.delay+q,2].double()
        hz=self.o[:,1:2]*m.free[:q]+(m.bias+m.gain*dem)@m.kernel[:q,:q].T
        oldhz=torch.cat([self.o[:,1:2],hz[:,:-1]],1)
        self.o=torch.stack([self.o[:,0]+.02*np.pi*(hz+oldhz).sum(1),hz[:,-1]],1).float()
        return path,yaw,pos
