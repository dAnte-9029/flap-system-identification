"""Common 20 ms state-increment head with the five ordinary causal backbones."""
import sys
import torch
from torch import nn
from common import ROOT
sys.path.insert(0,str(ROOT/"experiments/controlled_slow_fast_v1"))
from backbones import BACKBONES

class GRUBackbone(nn.Module):
    width=54
    def __init__(self,history_dim,context_dim):
        super().__init__()
        self.encoder=nn.GRU(history_dim,66,batch_first=True)
        self.bridge=nn.Linear(66,self.width)
        self.cell=nn.GRUCell(context_dim,self.width)
    def initialize(self,history,steps):
        return torch.tanh(self.bridge(self.encoder(history)[1][0]))
    def step(self,context,memory):
        h=self.cell(context,memory)
        return h,h

class MLPBackbone(nn.Module):
    width=64
    def __init__(self,history_dim,context_dim):
        super().__init__()
        self.encoder=nn.Sequential(nn.Flatten(1),nn.Linear(21*history_dim,76),nn.SiLU(),nn.Linear(76,48),nn.SiLU())
        self.decoder=nn.Sequential(nn.Linear(48+context_dim,self.width),nn.SiLU())
    def initialize(self,history,steps):
        return self.encoder(history)
    def step(self,context,memory):
        return self.decoder(torch.cat((memory,context),1)),memory

class Predictor(nn.Module):
    def __init__(self,name,mean,scale):
        super().__init__()
        self.register_buffer("mean",mean.clone())
        self.register_buffer("scale",scale.clone())
        cls={**BACKBONES,"mlp":MLPBackbone,"gru":GRUBackbone}[name]
        self.encoder=cls(len(mean),10)
        self.increment=nn.Linear(self.encoder.width,6)
        nn.init.normal_(self.increment.weight,std=.001)
        nn.init.zeros_(self.increment.bias)
    def forward(self,history,commands):
        h=(history-self.mean)/self.scale
        u=(commands-self.mean[6:10])/self.scale[6:10]
        memory=self.encoder.initialize(h,u.size(1))
        state=h[:,-1,:6];path=[state]
        for command in u.unbind(1):
            z,memory=self.encoder.step(torch.cat((state,command),1),memory)
            state=state+.1*self.increment(z)
            path.append(state)
        return torch.stack(path,1)*self.scale[:6]+self.mean[:6]
