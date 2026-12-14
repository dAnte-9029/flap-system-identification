"""Rollout-only read views. State and recurrent memory always advance."""
from base13 import *
from torch import nn
from torch.nn import functional as F
from copy import deepcopy

LAGS=(1,4,8,16)
COUNT=dict(gru=31272,lstm=29866,tcn=33564,transformer=34222,mlp=33474)

def pool(v,k,mode):
    n=v.size(2)-1
    h=max(0,n-k)
    parts=[v[:,:,:h],v[:,:,h:n],v[:,:,n:]]
    changed=False
    for j,source in enumerate(('PoolH','PoolR')):
        if mode in (source,'PoolBoth') and parts[j].size(2)>1:
            parts[j]=parts[j].mean(2,keepdim=True).expand_as(parts[j])
            changed=True
    return torch.cat(parts,2) if changed else v

def attend(layer,x,cache,k,mode):
    b,_,w=x.shape
    q,key,value=(t.reshape(b,1,3,16).transpose(1,2) for t in layer.qkv(layer.norm1(x)).chunk(3,-1))
    key,value=[torch.cat((old,new),2) for old,new in zip(cache,(key,value))]
    out=F.scaled_dot_product_attention(q,key,pool(value,k,mode))
    x=x+layer.output(out.transpose(1,2).reshape(b,1,w))
    return x+layer.ff(layer.norm2(x)),(key[:,:,-31:],value[:,:,-31:])

def taps(layer,x,cache,k,mode):
    d=layer.dilation
    a,b=cache[0],cache[d]
    if (k<d and mode in ('PoolH','PoolBoth')) or (k>=2*d and mode in ('PoolR','PoolBoth')):
        a=b=(a+b)*.5
    return layer.combine(a,b,x),cache[1:]+[x]

def records(x,past,mode):
    if not past:return None
    y=torch.stack([past[-d] for d in LAGS if len(past)>=d],1)
    if mode=='Current':return x[:,None].expand_as(y)
    if mode=='Mean':return y.mean(1,keepdim=True).expand_as(y)
    assert mode=='Separate'
    return y

class Branch(nn.Module):
    def __init__(self,p,seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+13000)
            self.ab=nn.Linear(10+p,12)
            self.out=nn.Linear(12,p,bias=False)
            nn.init.zeros_(self.out.weight)
        self.register_buffer('code',torch.eye(4,12))

    def forward(self,h,x,past,mode):
        r=records(x,past,mode)
        if r is None:return h
        n=r.size(1)
        a=self.ab(torch.cat((r,h[:,None].expand(-1,n,-1)),2))+self.code[:n]
        return h+self.out(F.silu(a).mean(1))

class Predictor(model_data.ExplicitPredictor):
    trace=None
    def read(self,x,mem,k):
        enc=self.encoder
        if self.name=='tcn':
            caches=mem
            x=enc.step_input(x)
            op=taps
        else:
            caches,pos,i=mem
            assert i==k+21
            x=(enc.step_input(x)+pos[i]).unsqueeze(1)
            op=attend
        updated=[]
        for j,(layer,cache) in enumerate(zip(enc.layers,caches)):
            y,c=op(layer,x,cache,k,self.mode)
            if self.trace is not None:
                base=op(layer,x,cache,k,'Full')[0]
                n=len(cache) if op==taps else cache[0].size(2)
                first=k-n
                last=k-layer.dilation if op==taps else k-1
                h=int(first<0)+int(last<0) if op==taps else max(0,n-k)
                r=(2 if op==taps else n)-h
                self.trace.append(dict(layer=j,k=k,first=first,last=last,H=h,R=r,write=k,
                    before=n,after=len(c) if op==taps else c[0].size(2),
                    active=int((h>=2 and self.mode in ['PoolH','PoolBoth']) or (r>=2 and self.mode in ['PoolR','PoolBoth'])),
                    ms=(y-base).square().mean().item(),energy=y.square().mean().item()))
            updated.append(c)
            x=y
        if op==taps:return x,updated
        return enc.final_norm(x[:,0]),(updated,pos,i+1)

    def forward(self,history,commands,initial):
        h=(history-self.mean)/self.scale
        u=(commands-self.mean[6:10])/self.scale[6:10]
        memory=self.encoder.initialize(h,u.size(1))
        state=(initial-self.mean[:6])/self.scale[:6]
        path=[state]
        past=[]
        for k,cmd in enumerate(u.unbind(1)):
            x=torch.cat((state,cmd),1)
            if self.name in LEAD:
                z,memory=self.read(x,memory,k)
            else:
                z,memory=self.encoder.step(x,memory)
                if self.mode in ADD:
                    z=self.branch(z,x,past,self.mode)
                    past.append(x)
            state=state+.1*self.increment(z)
            path.append(state)
        return torch.stack(path,1)*self.scale[:6]+self.mean[:6]

def construct(name,mode,seed,mean,scale):
    assert mode in (POOL+['Full'] if name in LEAD else ADD+['RU'] if name in R else ['Full'])
    base=Predictor(name,mean,scale)
    net=deepcopy(base)
    net.name,net.mode=name,mode
    count=COUNT[name]
    if mode in ADD:
        net.branch=Branch(net.encoder.width,seed)
        count=dict(gru=32700,lstm=31078)[name]
    assert all(torch.equal(v,net.state_dict()[k]) for k,v in base.state_dict().items())
    assert sum(p.numel() for p in net.parameters())==count
    return net
