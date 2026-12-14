"""C1: keep the original predictor and change only initialization and write-back."""
from setup12 import *
import inputs,study,torch,model_data
from torch import nn
from copy import deepcopy

COUNT={'gru':(31272,31408),'lstm':(29866,29841),'mlp':(33474,)}
def make_id(net,variant,seed):
    return f'{net}_{variant}_{seed}'

def state_hash(net,shared=False):
    h=hashlib.sha256()
    for k,v in net.named_parameters():
        if shared and not k.startswith(('encoder.cell.','increment.')):continue
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

class Flat(nn.Module):
    def __init__(self,name,cell,seed):
        super().__init__()
        d,h,w=CFG['flat'][name]
        self.lstm=name=='lstm'
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+CFG['flat_rng_offset'])
            self.encoder=nn.Sequential(nn.Flatten(1),nn.Linear(d,h),nn.SiLU(),nn.Linear(h,w))
        self.cell=cell

    def initialize(self,history,steps):
        y=self.encoder(history)
        if not self.lstm:return torch.tanh(y)
        h,c=y.chunk(2,1)
        return torch.tanh(h),c

    def step(self,context,memory):
        value=self.cell(context,memory)
        return (value[0] if self.lstm else value),value


class Fixed(model_data.ExplicitPredictor):
    def forward(self,history,commands,initial):
        h=(history-self.mean)/self.scale
        u=(commands-self.mean[6:10])/self.scale[6:10]
        m0=self.encoder.initialize(h,u.size(1))
        state=(initial-self.mean[:6])/self.scale[:6]
        path=[state]
        for command in u.unbind(1):
            z,_=self.encoder.step(torch.cat((state,command),1),m0)
            state=state+.1*self.increment(z)
            path.append(state)
        return torch.stack(path,1)*self.scale[:6]+self.mean[:6]


def construct(name,variant,seed,mean,scale):
    assert variant in ('RU','FU','RC','FC') and name in R
    cls=Fixed if variant[1]=='C' else model_data.ExplicitPredictor
    base=cls(name,mean,scale)
    net=deepcopy(base)
    if variant[0]=='F':
        net.encoder=Flat(name,net.encoder.cell,seed)
    assert state_hash(net,True)==state_hash(base,True)
    assert sum(p.numel() for p in net.parameters())==COUNT[name][int(variant[0]=='F')]
    return net


def batches(seed,device,n=10383):
    gen=torch.Generator(device=device).manual_seed(seed)
    for epoch in range(144):
        ix=torch.randperm(n,generator=gen,device=device)
        yield torch.cat([ix,ix[:41*256-n]])

@torch.inference_mode()
def forecast(net,h,u,device):
    net.eval()
    pieces=[]
    for i in range(0,len(h),256):
        hist,commands=[torch.tensor(x[i:i+256],device=device) for x in (h,u)]
        pieces.append(net(hist,commands,hist[:,-1,:6]).cpu().numpy())
    result=np.concatenate(pieces)
    assert result.shape==(len(h),101,6) and np.isfinite(result).all()
    return result
