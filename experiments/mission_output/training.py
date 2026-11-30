"""Matched physical-output training with the V11 sampler, optimizer and LR."""
from archive import ROOT, fit, Predictor, network, input_args, predict, settings
import numpy as np
import pandas as pd
import torch

def new_model(name, seed, stats):
    torch.manual_seed(seed)
    if name in ('P0','TransformerD1'):
        model = Predictor(network(name),name)
    else:
        from improvement import candidate
        model = Predictor(candidate(name),'P0')
    for key in ('ym','ys','um','us','em','es'):
        getattr(model,key).copy_(torch.as_tensor(stats[key]))
    return model.cuda()

def train(name, seed, stats, batch, roster, tag):
    model = new_model(name,seed,stats)
    dest = ROOT/'weights'/f'{tag}.pt'
    if dest.exists():
        model.net.load_state_dict(torch.load(dest,map_location='cpu',weights_only=False)['network'])
        return model.eval()
    net = model.net
    lr = torch.tensor(fit.schedule(1),device='cuda')
    opt = torch.optim.Adam(net.parameters(),lr=lr,capturable=True,fused=True)
    with torch.no_grad():
        h,tape=model.encode_inputs(*input_args(batch))
        target=(fit.tensor(batch['y'][:,26:])-model.ym)/model.ys
    plans,_=fit.sampling_plan(roster,seed,8000,False)
    weights=fit.tensor(np.asarray(stats['weights'],dtype='f4'))
    logs=[]
    for bs,(indices,_,_,first) in plans.items():
        ix=torch.zeros(bs,device='cuda',dtype=torch.long)
        total=torch.zeros((),device='cuda')
        def update():
            opt.zero_grad(set_to_none=False)
            prediction=net(h[ix],tape[ix])
            loss=((prediction-target[ix]).square().mean((0,1))*weights).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total.add_(loss.detach())
        for j,index in enumerate(indices):
            k=first+j
            ix.copy_(index)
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
                value=total.item()/400
                assert np.isfinite(value) and int(next(iter(opt.state.values()))['step'])==k
                logs.append(dict(step=k,loss=value,lr=fit.schedule(k)))
                total.zero_()
        del graph
    pd.DataFrame(logs).to_csv(ROOT/'logs'/f'{tag}.csv',index=False)
    torch.save(dict(network=net.state_dict(),stats=stats,step=k,seed=seed,
                    dates=sorted(roster.date.unique()),name=name),dest)
    return model.eval()
