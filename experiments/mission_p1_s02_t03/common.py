import sys, json, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D = Path(__file__).resolve().parent
O = Path('outputs/mission-p1-s02-t03')
C = json.loads((D/'config.json').read_text())
sys.path.insert(0, str(O/'base'))
import interface as t, models, poem, score

torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision('highest')
members = [(n,f,s) for n in C['main']+['POEM'] for f in range(3)
           for s in C.get(n,C['seeds'])]


class BR(nn.Module):
    def __init__(self):
        super().__init__()
        self.h = nn.Linear(364,56)
        self.r = nn.Linear(56,56)
        self.z = nn.Linear(6,16)
        self.blocks = nn.ModuleList(nn.Conv1d(16,16,3,dilation=2**j) for j in range(5))
        self.out = nn.Sequential(nn.Linear(79,64),nn.GELU(),nn.Linear(64,6))
        self.direct = nn.ModuleList(nn.Linear(26,50,bias=False) for _ in range(6))
        self.register_buffer('time',torch.arange(1,51).view(1,50,1)/50)

    def forward(self,x,m):
        h = F.gelu(self.h(torch.cat((x,m[:,:26]),2).flatten(1)))
        h = h+F.gelu(self.r(h))
        u = m[:,26:]
        a = F.gelu(self.z(u)).transpose(1,2)
        for b in self.blocks:
            a = a+F.gelu(b(F.pad(a,(2*b.dilation[0],0))))
        raw = torch.stack([b(x[:,:,i+2]) for i,b in enumerate(self.direct)],2)
        y = self.out(torch.cat((h[:,None].expand(-1,50,-1),a.transpose(1,2),u,
                                self.time.expand(len(x),-1,-1)),2))
        return y+raw+x[:,25:,2:]


class Adapt(poem.Poem):
    def forward(self,x,m):
        y,_,_,_,bad = self.core(x[:,:,2:],m[:,:26],m[:,26:],True)
        self.bad = bad.sum()
        return y


def model(n,s):
    torch.manual_seed(s)
    net = dict(BR=BR,TCN=models.TCN,SUBNET=models.Subnet,
               CT=lambda:models.Subnet(True),POEM=Adapt)[n]()
    if n=='POEM':
        for layer in net.attend:
            layer.dropout1.p = 0.
    return net


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def stream(f,s):
    return np.random.default_rng([s,f]).integers([25428,24330,14414][f],size=716800)


def features(y,u,p,c,held=False,device='cpu'):
    return models.prepare(y[:,:26]-c['center'],u,p,held,device,c)


def stats(m,i,f):
    y,u,p = m.y[i],m.u[i,:26],m.phase[i,:,1:]
    a = np.concatenate((u,np.cos(p),np.sin(p),p),2)
    mu,sd = a.mean((0,1)),a.std((0,1))
    mu[3:5],sd[3:5] = 0,1
    return dict(center=y.mean((0,1)).tolist(),state_scale=y.std((0,1)).clip(1e-6).tolist(),
                mark_center=mu.tolist(),mark_scale=sd.clip(1e-6).tolist(),
                clock=dict(m.clocks[f],delay=int(m.clocks[f]['delay'])),
                keys=t.digest(m.rows.iloc[i]),windows=len(i))


def check(m,f,i,c):
    y,u,p = m.y[i],m.u[i],m.phase[i]
    for held in (False,True):
        x,a = features(y,u,p,c,held)
        ref = list(m.inputs(f,'train',m.index[i],held))
        raw = np.concatenate([np.concatenate([v['ref'][:,-1],v['cs'][:,:2],
                              v['hz'][:,None]],1)[:,None] for v in ref],1)
        past = np.concatenate((u[:,:26],np.cos(p[:,:,:1]),np.sin(p[:,:,:1]),p[:,:,1:]),2)
        np.testing.assert_allclose(a,(np.concatenate((past,raw),1)-c['mark_center'])/c['mark_scale'],atol=1e-6)
        np.testing.assert_allclose(x.numpy()*c['state_scale']+c['center'],y,atol=2e-6)
        if not held:
            base = a
        else:
            assert torch.equal(base[:,:27],a[:,:27])
            assert torch.equal(base[:,:27+c['clock']['delay'],3:],a[:,:27+c['clock']['delay'],3:])
    j = 37
    pert = u.copy()
    pert[:,j:,2] += .1
    tail = np.full((len(y),1,8),np.nan)
    xx,b = features(np.concatenate((y,tail),1),pert,np.concatenate((p,tail[:,:,:2]),1),c)
    d = j+c['clock']['delay']
    assert torch.equal(xx,x) and torch.equal(base[:,:j],b[:,:j])
    assert torch.equal(base[:,:d,3:],b[:,:d,3:]) and (base[:,d,5]!=b[:,d,5]).all()
    assert not torch.equal(base[:,27:],base[:,26:-1])
    for n in C['main']+['POEM']:
        net = model(n,17).cuda()
        x0,a0,b0 = x.cuda(),base.cuda(),b.cuda()
        if n=='POEM':
            old = poem.Poem().cuda().eval()
            old.load_state_dict(net.state_dict())
            with torch.no_grad():
                assert torch.equal(old(x0,a0),net.eval()(x0,a0))
            assert all(l.dropout1.p==0 and l.dropout2.p==l.dropout.p==l.self_attn.dropout==.1
                       for l in net.attend)
        if n=='BR':
            assert sum(q.numel() for q in net.parameters())==40974
        for train in (False,True):
            net.train(train)
            torch.manual_seed(17)
            v = net(x0,a0)
            torch.manual_seed(17)
            w = net(x0,b0)
            torch.testing.assert_close(v[:,:j-26],w[:,:j-26],rtol=0,atol=1e-6)
            assert (v[:,j-26:]!=w[:,j-26:]).any() and v.isfinite().all()
            if train:
                v.square().mean().backward()
                assert all(q.grad is not None and q.grad.isfinite().all() for q in net.parameters())
        print(f,n,'passed',flush=True)


if __name__=='__main__':
    m = t.Mission()
    lock = {}
    for f in range(3):
        i = m.positions(f,'train',m.keys(f,'train'))
        assert len(i)==[25428,24330,14414][f]
        c = stats(m,i,f)
        check(m,f,i[::len(i)//3][:3],c)
        c['streams'] = {s:dict(sha256=digest(stream(f,s)),unique=len(np.unique(stream(f,s))))
                        for s in C['seeds']}
        lock[f] = c
    if (D/"lock.json").exists():
        assert json.loads((D/"lock.json").read_text()) == json.loads(json.dumps(lock))
        sys.exit(0)
    with (D/'lock.json').open('x') as fp:
        json.dump(lock,fp,indent=2)
