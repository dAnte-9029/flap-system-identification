"""Fit capacity-matched conditional readouts on frozen V2 OOF trajectories."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
from screen import HERE, EXP, inputs, score, summarize, MODEL, AXES
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
sys.path.insert(0, str(EXP/'mission_angular_v16'))
from v16 import fit
from model import gpu

ARMS=('direct','predicted','oracle')


def tape(seq):
    means=seq.cumsum(1)/np.arange(1,51,dtype='f4')[None,:,None]
    delta=seq-seq[:,np.maximum(np.arange(50)-3,0)]
    return np.concatenate((seq,means,delta),axis=-1)


def prepare(data, stats=None):
    _,history,past,u,pred,exe,target,_=data
    static=np.column_stack((history,past))
    lead=np.broadcast_to(np.arange(50,dtype='f4')[None,:,None],(len(static),50,1))
    temporal=np.concatenate((tape(u),tape(pred),lead),axis=-1)
    pairs=[static,temporal,exe]
    if stats is None:
        stats=[(a.reshape(-1,a.shape[-1]).mean(0,dtype='f8').astype('f4'),
                a.reshape(-1,a.shape[-1]).std(0,dtype='f8').astype('f4').clip(1e-4)) for a in pairs]
    tensors=[torch.tensor((a-mu)/std,device='cuda') for a,(mu,std) in zip(pairs,stats)]
    return (*tensors,torch.tensor(target,device='cuda')),stats


class Predictor(nn.Module):
    def __init__(self,dim_static,dim_temporal):
        super().__init__()
        self.hist=nn.Linear(dim_static,32)
        self.time=nn.Linear(dim_temporal,32)
        self.execution=nn.Sequential(nn.Tanh(),nn.Linear(32,13))
        self.motion=nn.Sequential(nn.Linear(58,32),nn.Tanh(),nn.Linear(32,8))
        nn.init.zeros_(self.motion[-1].weight)
        nn.init.zeros_(self.motion[-1].bias)
        self.register_buffer('times',torch.arange(1,51,dtype=torch.float32).reshape(1,50,1))

    def forward(self,static,temporal,oracle=None):
        state=self.hist(static)[:,None]+self.time(temporal)
        pred=self.execution(state)
        a=pred if oracle is None else oracle
        x=torch.cat((state.tanh(),a,a.cumsum(1)/self.times),-1)
        return self.motion(x),pred


def train_one(data, stats, seed, arm, ys, w):
    h,t,a,y=data
    torch.manual_seed(seed)
    net=Predictor(h.shape[-1],t.shape[-1]).cuda()
    lr=torch.tensor(fit.schedule(1),device='cuda')
    opt=torch.optim.Adam(net.parameters(),lr=lr,capturable=True,fused=True)
    logs=[]
    with np.load(EXP/'mission_history_v13/weights'/f'plan_{seed}.npz') as plan:
        assert len(plan['learn'])==len(h)
        for bs, first in [(32,1),(128,3201)]:
            ids=torch.tensor(plan[f'{bs}_indices'],device='cuda')
            ix=torch.empty(bs,device='cuda',dtype=torch.int64)
            totals=torch.zeros(2,device='cuda')
            def update():
                opt.zero_grad(set_to_none=False)
                delta,execution=net(h[ix],t[ix],a[ix] if arm=='oracle' else None)
                motion=((delta-y[ix]/ys).square()*w).mean()
                aux=(execution-a[ix]).square().mean()
                loss=motion if arm=='direct' else motion+.1*aux
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                totals.add_(torch.stack([motion.detach(),aux.detach()]))
            graph=None
            for j,idx in enumerate(ids):
                k=first+j
                ix.copy_(idx)
                lr.fill_(fit.schedule(k))
                if j==0:
                    update()
                elif j==1:
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        update()
                    graph.replay()
                else:
                    graph.replay()
                if k%400==0:
                    motion,aux=totals.cpu().tolist()
                    assert np.isfinite(motion+aux)
                    logs.append(dict(step=k,motion=motion/400,aux=aux/400,lr=lr.item()))
                    totals.zero_()
            del graph
    assert next(iter(opt.state.values()))['step'].item()==8000
    name=f'{arm}_{seed}'
    pd.DataFrame(logs).to_csv(HERE/f'{name}_log.csv',index=False)
    torch.save(dict(state=net.state_dict(),stats=stats,ys=ys.cpu(),weights=w.cpu(),seed=seed,arm=arm,steps=8000,
                    model=MODEL,params=sum(p.numel() for p in net.parameters())), HERE/f'{name}.pt')
    return net


@torch.inference_mode()
def evaluate(net, data, ys, arm):
    h,t,a,y=data
    corrections=[]; execution=[]
    for x,z,f in zip(h.split(128),t.split(128),a.split(128)):
        delta,act=net(x,z,f if arm=='oracle' else None)
        corrections.append((delta*ys).cpu().numpy())
        execution.append(act.cpu().numpy())
    return np.concatenate(corrections),np.concatenate(execution)


def main():
    print('GPU',gpu(),flush=True)
    train=inputs('train')
    tr,stats=prepare(train)
    threshold=np.quantile(train[-1],.75)
    output=[]; acts=[]
    for seed in (17,23,42):
        val=inputs('dev',seed)
        dv,_=prepare(val,stats)
        r=val[0]
        ck=torch.load(EXP/'mission_output_v15/weights'/f'{MODEL}_{seed}_8000.pt',map_location='cpu',weights_only=False)
        ys,w=[torch.tensor(ck['stats'][k],device='cuda',dtype=torch.float32) for k in ('ys','weights')]
        for arm in ('V2',*ARMS):
            if arm=='V2':
                err=val[-2]
            else:
                net=train_one(tr,stats,seed,arm,ys,w)
                delta, standardized=evaluate(net,dv,ys,arm)
                err=val[-2]-delta
                np.save(HERE/f'{arm}_{seed}_dev.npy',val[4]+delta)
                if arm=='predicted':
                    exe=standardized*stats[2][1]+stats[2][0]
                    hold=val[2][:,-13:,None].transpose(0,2,1)
                    np.save(HERE/f'execution_{seed}_dev.npy',exe)
                    for (day,flight),ii in r.groupby(['date','flight']).indices.items():
                        for horizon,sl in [('near',slice(0,10)),('mid',slice(10,25)),('late',slice(25,50))]:
                            y=val[5][ii,sl]
                            a=(exe[ii,sl]-y)**2
                            h=(hold[ii]-y)**2
                            for j in range(13):
                                acts.append(dict(seed=seed,date=day,flight=flight,horizon=horizon,channel=j,
                                                 pred_rmse=np.sqrt(a[:,:,j].mean()),hold_rmse=np.sqrt(h[:,:,j].mean())))
            records=[]
            score(records,err,r,threshold,val[-1],'DEV',seed)
            output.extend([dict(arm=arm,**rec) for rec in records])
            print(seed,arm,flush=True)
        summarize(pd.DataFrame(output),'dev')
        pd.DataFrame(acts).to_csv(HERE/'execution_flight.csv.gz',index=False)

if __name__=='__main__':
    main()
