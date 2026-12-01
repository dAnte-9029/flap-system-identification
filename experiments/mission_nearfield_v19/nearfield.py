"""An eight-axis local readout on the A+C base. All inference inputs are causal."""
import json
from pathlib import Path
import sys

import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mission_angular_v16'))
import v16

STEPS=10
WIDTH=32
# First 100 ms fully active, linear taper to zero at 220 ms.
GATE=torch.tensor([1.,1.,1.,1.,1.,5/6,4/6,3/6,2/6,1/6])


def frozen(seed,fold=None):
    if fold is None:
        ck=v16.ck(v16.AB_PHASE,seed)
        clock=ck['clock']
    else:
        ck=torch.load(v16.HERE/'weights'/f'{v16.AB_PHASE}_fold{fold}.pt',map_location='cpu',weights_only=False)
        clock=json.loads((v16.OUT/f'clock{fold}.json').read_text())
    model=v16.wrapper(v16.AB_PHASE,seed,ck['stats'],clock)
    model.net.load_state_dict(ck['network'])
    return model,ck['stats'],clock


def base_features(base,h,tape):
    temporal=base.base
    origin=h[:,-1,:8]
    ctx=torch.cat([origin,temporal.enc(h)[1][0]],-1)
    token=temporal.project(torch.cat([ctx[:,None].expand(-1,50,-1),tape[:,:,:3]],-1))
    token=token+temporal.phase(tape[:,:,3:])
    forcing=temporal.layers(token.transpose(1,2)).transpose(1,2)
    # Project features into the eight common axis coordinates before pooling independently fitted folds.
    projected=temporal.output(forcing)
    raw=origin[:,None]+projected
    taps=(h.index_select(1,base.history_indices)*base.mask).flatten(1)[:,None].expand(-1,50,-1)
    skip=base.readout(torch.cat([taps,taps*base.lead],-1))
    base_y=torch.cat([raw[:,:,:2],raw[:,:,2:5]+skip,raw[:,:,5:]],-1)
    local=torch.cat([base_y[:,:STEPS],projected[:,:STEPS],tape[:,:STEPS]],-1)
    return base_y,local


class LocalHead(nn.Module):
    def __init__(self,propagate):
        super().__init__()
        self.propagate=propagate
        self.initial=nn.Linear(26*13,WIDTH)
        self.cell=nn.GRU(8+8+7,WIDTH,batch_first=True)
        self.weight=nn.Parameter(torch.zeros(STEPS,8,26*8+8+WIDTH))
        self.bias=nn.Parameter(torch.zeros(STEPS,8))
        self.register_buffer('gate',GATE.reshape(1,STEPS,1))

    def forward(self,h,local):
        start=self.initial(h.flatten(1)).tanh()
        if self.propagate:
            state,_=self.cell(local,start[None])
        else:
            batch,steps,dim=local.shape
            each=start[:,None].expand(-1,steps,-1).reshape(1,batch*steps,WIDTH).contiguous()
            state,_=self.cell(local.reshape(batch*steps,1,dim),each)
            state=state.reshape(batch,steps,WIDTH)
        history=h[:,:,:8].flatten(1)[:,None].expand(-1,STEPS,-1)
        features=torch.cat([history,local[:,:,:8],state],-1)
        return self.gate*(torch.einsum('bkd,kod->bko',features,self.weight)+self.bias)

    @torch.no_grad()
    def merge_b(self,old):
        # Absorb the original B coefficients into the angular rows of the ONE readout.
        scale=self.gate.reshape(STEPS,1,1)
        self.weight[:,5:,:26*8+8].add_(old.weight/scale)
        self.bias[:,5:].add_(old.bias/scale.squeeze(-1))


class NearField(nn.Module):
    def __init__(self,base,head):
        super().__init__()
        self.base=base
        self.head=head

    def forward(self,h,tape):
        pred,local=base_features(self.base,h,tape)
        return torch.cat([pred[:,:STEPS]+self.head(h,local),pred[:,STEPS:]],1)


class DenseEight(nn.Module):
    """Matched linear ablation: expand B to eight rows and keep the same taper."""
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.zeros(STEPS,8,26*8+8))
        self.bias=nn.Parameter(torch.zeros(STEPS,8))
        self.register_buffer('gate',GATE.reshape(1,STEPS,1))

    def forward(self,h,local):
        motion=h[:,:,:8].flatten(1)[:,None].expand(-1,STEPS,-1)
        x=torch.cat([motion,local[:,:,:8]],-1)
        return self.gate*(torch.einsum('bkd,kod->bko',x,self.weight)+self.bias)
