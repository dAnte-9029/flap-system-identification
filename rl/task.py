"""Local straight segment in the initial heading frame (Down positive)."""
import numpy as np
import torch
from actions import read,roster

class Task:
    def __init__(self,split,device):
        y=read('train','y'); origin=y[:,25]
        self.vlo,self.vhi=np.quantile(origin[:,2],[.1,.9])
        self.banklimit=np.quantile(abs(origin[:,0]),.8)
        self.cross_scale=float(np.quantile(abs(y[:,26:,3].mean(1)),.75))
        self.height_scale=float(np.quantile(abs(y[:,26:,4].mean(1)),.75))
        w=y[:,25:75]
        dy=.02*((w[:,:,6]*np.sin(w[:,:,0])+w[:,:,7]*np.cos(w[:,:,0]))/np.cos(w[:,:,1])).sum(1)
        self.head_scale=float(np.quantile(abs(dy),.75))
        self.ys=torch.tensor(origin.std(0).clip(.03),device=device)
        self.ym=torch.tensor(origin.mean(0),device=device)
        u=read('train','u')[:,25]
        self.um=torch.tensor(u.mean(0),device=device); self.us=torch.tensor(u.std(0).clip(.001),device=device)
        r=roster(split)
        h=read(split,'y')[r.index,25]
        self.roster=r[(h[:,2]>=self.vlo)&(h[:,2]<=self.vhi)&(abs(h[:,0])<=self.banklimit)]
        self.groups=[g.index.to_numpy() for _,g in self.roster.groupby('flight')]

    def sample(self,n,rng):
        return np.array([rng.choice(self.groups[j]) for j in rng.integers(len(self.groups),size=n)])
    def evaluation(self):
        ids=np.concatenate([g[np.linspace(0,len(g)-1,4,dtype=int)] for g in self.groups])
        return ids,np.random.default_rng(20261204).uniform(-1,1,(len(ids),2))

    def errors(self,pos,yaw):
        t=self.target[:,0,None]
        progress=pos[:,:,0]*t.cos()+pos[:,:,1]*t.sin()
        cross=-pos[:,:,0]*t.sin()+pos[:,:,1]*t.cos()
        height=pos[:,:,2]-self.target[:,1,None]
        heading=torch.atan2((yaw-t).sin(),(yaw-t).cos())
        return progress,cross,height,heading
