"""HistorySkip with a matched history branch or direct GRU input extension."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mission_history_v13'))
from train_history import HistoryModel, torch
from torch import nn

class StateModel(HistoryModel):
    def __init__(self, kind, width):
        super().__init__('full')
        self.kind=kind
        if kind=='direct':
            prev=self.base.enc
            enc=nn.GRU(13+width,16,batch_first=True)
            with torch.no_grad():
                for key,value in prev.named_parameters():
                    if key=='weight_ih_l0':
                        enc.weight_ih_l0.zero_()
                        enc.weight_ih_l0[:,:13].copy_(value)
                    else: getattr(enc,key).copy_(value)
            self.base.enc=enc
        if kind in ('fusion','capacity'):
            self.compress=nn.Linear(4*width,16)
            self.modulate=nn.Linear(16,64)
            nn.init.zeros_(self.modulate.weight)
            nn.init.zeros_(self.modulate.bias)
            self.register_buffer('anchors',torch.tensor([0,10,20,25]))
            # Fixed input width for the capacity control, with no trainable adapter.
            self.register_buffer('original_columns',torch.arange(width)%13)

    def forward(self,h,tape,extra):
        origin=h[:,-1:,:8]
        enc_in=torch.cat([h,extra],-1) if self.kind=='direct' else h
        ctx=torch.cat([origin[:,0],self.base.enc(enc_in)[1][0]],-1)
        token=self.base.project(torch.cat([ctx[:,None].expand(-1,50,-1),tape[:,:,:3]],-1))+self.base.phase(tape[:,:,3:])
        z=self.base.layers(token.transpose(1,2)).transpose(1,2)
        if self.kind in ('fusion','capacity'):
            source=h.index_select(-1,self.original_columns) if self.kind=='capacity' else extra
            code=self.compress(source.index_select(1,self.anchors).flatten(1)).tanh()
            gamma,beta=self.modulate(code).unsqueeze(1).chunk(2,-1)
            z=z+gamma*z+beta
        delta=self.base.output(z)
        taps=h.index_select(1,self.history_indices).flatten(1)[:,None].expand(-1,50,-1)
        skip=self.readout(torch.cat([taps,taps*self.lead],-1))
        delta=torch.cat([delta[:,:,:2],delta[:,:,2:5]+skip,delta[:,:,5:]],-1)
        return origin+(delta.cumsum(1) if self.kind=='adjacent' else delta)
