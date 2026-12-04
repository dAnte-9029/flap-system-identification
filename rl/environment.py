import numpy as np
import torch
from actions import Decoder,Neighbors,features,read,roster
from block_dynamics import Dynamics,turn
from task import Task

class Environment:
    def __init__(self,model,split,n,kind,q=10,record=False,task_seconds=4.,device='cuda'):
        self.n=n;self.q=q;self.dt=q*.02;self.task_seconds=task_seconds;self.device=device
        self.decoder=Decoder(q,kind,device);self.task=Task(split,device)
        self.dyn=Dynamics(model,split,device);self.rng=np.random.default_rng(17)
        self.record=record
        if record:
            ids=np.arange(0,len(read('train','u')),3)
            u=read('train','u')[ids]; h=read('train','y')[ids,25];g=roster('train').flight.values[ids]
            self.seq=Neighbors(features(u[:,25],u[:,26:26+q]),g)
            self.joint=Neighbors(np.column_stack([h,u[:,26]]),g)
        self.reset()

    def reset(self,ids=None,offsets=None):
        if ids is None:ids=self.task.sample(self.n,self.rng)
        if offsets is None:offsets=self.rng.uniform(-1,1,(len(ids),2))
        self.dyn.reset(ids);self.origin=self.dyn.hist_u[:,-1].clone()
        self.speed=self.dyn.h[:,-1,2].clone()
        self.task.target=torch.tensor(offsets,dtype=torch.float32,device=self.device)*torch.tensor(
            [self.task.head_scale,self.task.height_scale],device=self.device,dtype=torch.float32)
        self.time=torch.zeros_like(self.speed); self.high_water=self.time.clone()
        return self.observe()

    def replace(self,index):
        # Keep other environments, their commands, clocks and task clocks intact.
        ix=np.flatnonzero(index)
        if not len(ix):return
        fields=[(self.dyn,x) for x in ('h','ang','hist_u','o','yaw','pos')]+[(self,x) for x in ('origin','speed','time','high_water')]+[(self.task,'target')]
        old=[getattr(obj,k) for obj,k in fields]
        self.reset(self.task.sample(len(ix),self.rng))
        for (obj,k),full in zip(fields,old):
            full[ix]=getattr(obj,k);setattr(obj,k,full)

    def observe(self):
        d=self.dyn;t=self.task
        prog,cross,z,head=t.errors(d.pos[:,None],d.yaw[:,None])
        y=(d.h[:,-1]-t.ym)/t.ys
        u=(d.hist_u[:,-1]-t.um)/t.us
        h=head[:,0]
        return torch.cat([y,u,(cross/t.cross_scale),(z/t.height_scale),h.sin()[:,None],h.cos()[:,None],
                          (prog/(self.task_seconds*self.speed[:,None])),(self.time/self.task_seconds)[:,None],
                          d.o[:,:1].sin(),d.o[:,:1].cos(),(d.o[:,1:2]-4)],1).nan_to_num().clamp(-20,20)

    @torch.no_grad()
    def step(self,action,fixed=False):
        d=self.dyn;t=self.task;previous=d.hist_u[:,-1].clone();state0=d.h[:,-1].clone()
        cmd=self.origin[:,None].expand(-1,self.q,-1) if fixed else self.decoder(previous,action)
        y,yaw,pos=d.step(cmd)
        progress,cross,height,heading=t.errors(pos,yaw)
        diff=torch.diff(cmd,dim=1,prepend=previous[:,None])
        rate=diff/t.us/.02
        distance=(cross.square()+height.square()).sqrt()
        limit=self.speed*self.task_seconds
        peak=torch.maximum(self.high_water,torch.minimum(progress.max(1).values,limit))
        gain=peak-self.high_water;self.high_water=peak
        # Cost is integrated on the original physical grid.
        cost=(cross/t.cross_scale).square()+(height/t.height_scale).square()+.5*(heading/t.head_scale).square()
        reward=.5*gain/self.speed-.02*(cost.clamp_max(36)+.0001*rate.square().mean(2)).sum(1)
        bad=(~torch.isfinite(y).all((1,2)))|(~torch.isfinite(pos).all((1,2)))|(abs(cross)>6*t.cross_scale).any(1)|(abs(height)>6*t.height_scale).any(1)|(abs(y[:,:,0])>1.2).any(1)|(abs(y[:,:,1])>1.1).any(1)
        self.time=self.time+self.dt
        completed=(self.time>=self.task_seconds-1e-5)&~bad
        truncated=(self.time>=4.-1e-5)&~completed&~bad
        reward=torch.nan_to_num(reward,nan=-36*self.dt)-bad.float()*(4.+(self.task_seconds-self.time).clamp_min(0)*12)
        info=dict(failed=bad,completed=completed,truncated=truncated)
        if self.record:
            n=lambda x:x.cpu().numpy()
            z=y.clone();z=turn(z,yaw)
            states=torch.cat([state0[:,None],z[:,:-1]],1)
            info.update(path2=n(distance.square().mean(1)),height2=n(height.square().mean(1)),head2=n(heading.square().mean(1)),
                        progress=n(progress[:,-1]),smooth2=n(rate.square().mean((1,2))),cross2=n(cross.square().mean(1)),
                        state_exit=self.joint.outside(n(torch.cat([states,cmd],2))).any(1),
                        seq_exit=self.seq.outside(features(n(previous),n(cmd))),position=n(pos[:,-1]),target=n(t.target),
                        endpoint=n(((pos[:,-1,0]-limit*t.target[:,0].cos()).square()+(pos[:,-1,1]-limit*t.target[:,0].sin()).square()+height[:,-1].square()).sqrt()))
        return self.observe(),reward,bad|completed|truncated,info
