"""Isolate direct multi-time history access in the velocity head."""
from archive import network
import torch
from torch import nn

class VelocitySkip(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.base=network('P0')
        self.name=name
        self.readout=nn.Linear(104,3)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.register_buffer('history_indices',torch.tensor([0,10,20,24]))
        self.register_buffer('lead',torch.arange(1,51).reshape(1,50,1)/50)

    def forward(self,h,tape):
        base=self.base
        origin=h[:,-1,:8]
        ctx=torch.cat([origin,base.enc(h)[1][0]],dim=-1)
        token=base.project(torch.cat([ctx[:,None].expand(-1,50,-1),tape[:,:,:3]],dim=-1))+base.phase(tape[:,:,3:])
        pred=origin[:,None]+base.output(base.layers(token.transpose(1,2)).transpose(1,2))
        if self.name=='HistorySkip':
            signals=h.index_select(1,self.history_indices).flatten(1)
        else:
            signals=torch.cat([ctx,torch.tanh(ctx),torch.sin(ctx[:,:4])],dim=1)
        z=signals[:,None].expand(-1,50,-1)
        velocity=pred[:,:,2:5]+self.readout(torch.cat([z,z*self.lead],dim=-1))
        return torch.cat([pred[:,:,:2],velocity,pred[:,:,5:]],dim=-1)

def candidate(name):
    assert name in ('ContextSkip','HistorySkip')
    return VelocitySkip(name)

if __name__=='__main__':
    from archive import fit, predict, settings
    from training import train
    from metrics import RESULT,SEEDS,score,summaries,pd
    fit.gpu()
    b,r=fit.dataset('train');dev,frame=fit.dataset('dev')
    primary=frame.query("scope=='new_mission'")
    rows=[]
    for seed in SEEDS:
        for name in ('HistorySkip','ContextSkip'):
            model=train(name,seed,settings('D2')[0],b,r,f'{name}_{seed}')
            pred=predict(model,dev)
            rows+=score(pred[primary.index],'dev',primary,name,seed)
            print(name,seed,sum(p.numel() for p in model.parameters()),flush=True)
    df=pd.DataFrame(rows);df.to_csv(RESULT/'improvement_flight.csv.gz',index=False)
    for k,v in zip(('days','summary'),summaries(df)):v.to_csv(RESULT/f'improvement_{k}.csv',index=False)
