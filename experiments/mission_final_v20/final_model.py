from pathlib import Path
import sys
import torch
from torch import nn
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'mission_nearfield_v19'))
from nearfield import NearField, LocalHead, DenseEight, base_features, v16

class MLPHead(LocalHead):
    def __init__(self):
        super().__init__(False)
        del self.cell
        self.mapping=nn.Sequential(nn.Linear(55,62),nn.Tanh(),nn.Linear(62,32),nn.Tanh())

    def forward(self,h,local):
        start=self.initial(h.flatten(1)).tanh()[:,None].expand(-1,10,-1)
        state=self.mapping(torch.cat([start,local],-1))
        x=torch.cat([h[:,:,:8].flatten(1)[:,None].expand(-1,10,-1),local[:,:,:8],state],-1)
        return self.gate*(torch.einsum('bkd,kod->bko',x,self.weight)+self.bias)

class FinalModel(NearField):
    def __init__(self,arm,seed):
        torch.manual_seed(seed)
        base=v16.build(v16.AB_PHASE).baseline
        head=MLPHead() if arm=='mlp' else DenseEight() if arm=='dense' else LocalHead(arm=='prop')
        super().__init__(base,head)
        self.phase=arm not in ('B','AB')
        if arm in ('B','BC'):
            with torch.no_grad():
                self.base.readout.weight.zero_()
                if self.base.readout.bias is not None:
                    self.base.readout.bias.zero_()
            self.base.readout.requires_grad_(False)
        if not self.phase:
            self.base.base.phase.requires_grad_(False)

    def forward(self,h,tape):
        if not self.phase:
            tape=torch.cat([tape[:,:,:3],torch.zeros_like(tape[:,:,3:])],-1)
        pred,local=base_features(self.base,h,tape)
        c=self.head(h,local)
        if self.training:
            return torch.cat([pred[:,:10]+c,pred[:,10:]],1)
        tail=c[:,-1:]*c.new_tensor([.896,.648,.352,.104])[None,:,None]
        return torch.cat([pred[:,:10]+c,pred[:,10:14]+tail,pred[:,14:]],1)

class SequenceControl(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.enc=nn.Sequential(nn.Flatten(),nn.Linear(26*13,32),nn.GELU()) if arm=='MLP' else nn.GRU(13,32,batch_first=True)
        if arm=='LSTM':
            self.reader=nn.LSTM(3,32,batch_first=True)
        elif arm=='GRU':
            self.reader=nn.GRU(3,32,batch_first=True)
        else:
            self.reader=nn.Sequential(nn.Linear(32+50*3+1,128),nn.GELU(),nn.Linear(128,32))
        self.out=nn.Linear(32,8)

    def forward(self,h,t):
        u=t[:,:,:3]
        ctx=self.enc(h)[None] if self.arm=='MLP' else self.enc(h)[1]
        if self.arm=='MLP':
            # Prefix mask preserves causal reference access at each forecast horizon.
            steps=torch.arange(50,device=h.device)
            prefix=(u[:,None]*(steps[None,:]<=steps[:,None])[None,:,:,None]).flatten(2)
            features=torch.cat([ctx[0,:,None].expand(-1,50,-1),prefix,(steps/49).expand(len(h),-1)[:,:,None]],-1)
            z=self.reader(features)
        else:
            init=(ctx,torch.zeros_like(ctx)) if self.arm=='LSTM' else ctx
            z=self.reader(u,init)[0]
        return h[:,-1:,:8]+self.out(z)

class MotionChannels(nn.Sequential):
    def forward(self,h,t):
        return self[0](h,t)[:,:,:8]

def build_arm(arm,seed):
    torch.manual_seed(seed)
    if arm in ('GRU','MLP','LSTM'):
        return SequenceControl(arm)
    if arm=='GRUcontext':
        from dynamics import GRUForecast
        class ContextGRU(GRUForecast):
            def forward(self,h,t):
                return super().forward(h,t[:,:,:3])
        return ContextGRU(False)
    if arm=='Transformer':
        return v16.fit.make('Transformer')
    if arm=='V2':
        return v16.build(v16.AB_PHASE)
    if arm in ('P0','P2'):
        return v16.fit.network(arm)
    if arm=='wide':
        from baselines import CausalBlock
        base=v16.build(v16.AB_PHASE).baseline
        width=53
        t=base.base
        t.project=nn.Linear(27,width)
        t.phase=nn.Linear(4,width,bias=False)
        nn.init.zeros_(t.phase.weight)
        t.layers=nn.Sequential(*[CausalBlock(width,d) for d in (1,2,4,8,16)])
        t.output=nn.Linear(width,8)
        return base
    if arm=='M5':
        return MotionChannels(v16.fit.make('M5'))
    return FinalModel(arm,seed)

def load_final(seed,device='cpu'):
    """Restore a frozen full-data V20 predictor for physical-unit replay."""
    if seed not in v16.SEEDS:
        raise ValueError(f'Expected one of {v16.SEEDS}, got {seed}')
    from verify_models import checkpoint,wrapper
    ck=checkpoint(OUT.parent/'mission_nearfield_v19'/'weights'/f'joint_direct_{seed}.pt')
    net=FinalModel('Full',seed)
    net.load_state_dict(ck['network'])
    return wrapper(net,ck['stats'],ck['clock']).to(device).eval()
