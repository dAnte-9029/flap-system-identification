"""V13 fixed-budget training and restartable Mission-only experiments."""
import argparse
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'mission_output'))
from archive import fit, Predictor, settings, data
from improvement import VelocitySkip
from metrics import array, roster, SEEDS
import numpy as np
import pandas as pd
import torch

class HistoryModel(VelocitySkip):
    def __init__(self, name):
        super().__init__('HistorySkip')
        self.variant = name
        if name in ('quadratic','linear_capacity'):
            self.extra_time=torch.nn.Linear(52,3,bias=False)
            torch.nn.init.zeros_(self.extra_time.weight)
        mask = torch.ones(13)
        if name in ('motion','heading','velocity'):
            mask[10:] = 0
        if name in ('motion','control','velocity'):
            mask[8:10] = 0
        if name == 'velocity':
            mask[:2] = mask[5:8] = 0
        self.register_buffer('mask', mask)

    def forward(self, h, tape):
        pred = self.base(h,tape)
        hist = h.index_select(1,self.history_indices)
        if self.variant == 'origin':
            hist = h[:,-1:].expand_as(hist)
        z = (hist*self.mask).flatten(1)[:,None].expand(-1,50,-1)
        timed = z if self.variant == 'constant' else z*self.lead
        vel = self.readout(torch.cat([z,timed],-1))
        if self.variant == "quadratic":
            vel=vel+self.extra_time(z)*self.lead.square()
        if self.variant == "linear_capacity":
            vel=vel+self.extra_time(z.tanh())*self.lead
        return torch.cat([pred[:,:,:2],pred[:,:,2:5]+vel,pred[:,:,5:]],-1)

def encoded(split, model, ids):
    def get(key):
        return torch.as_tensor(array(split+'_'+key)[ids].copy(),device='cuda')
    y, u = get('y'),get('u')
    h,tape = model.encode_inputs(y[:,:26],get('head'),u,None,None)
    return h,tape,(y[:,26:]-model.ym)/model.ys

def gradients(net, prediction, target, weights):
    params = list(net.base.enc.parameters())+list(net.base.layers.parameters())
    errors=(prediction-target).square().mean((0,1))*weights
    vectors=[]
    for group in (errors[2:5],errors[5:]):
        vectors.append(torch.cat([v.flatten() for v in torch.autograd.grad(group.sum()/8,params,retain_graph=True)]))
    x,y=vectors
    return dict(v_grad=x.norm().item(),w_grad=y.norm().item(),cos=torch.nn.functional.cosine_similarity(x,y,dim=0).item())

def train(name,seed,fold=None,stop_at_3200=False):
    tag = f'{name}_{seed}' + ('' if fold is None else f'_fold{fold}')
    dest = HERE/'weights'/f'{tag}.pt'
    predictions = HERE/'predictions'/f'{tag}.npy'
    if predictions.exists() and dest.exists():
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    r = roster('train')
    learn = np.flatnonzero(np.ones(len(r),bool) if fold is None else r.fold!=fold)
    stats = settings('D2')[0] if fold is None else torch.load(
        HERE.parent/'mission_output'/'weights'/f'fold{fold}_P0.pt',map_location='cpu',weights_only=False)['stats']
    if name.startswith('B'):
        from mechanism import AngularModel
        net=AngularModel(name,stats)
    else:
        net=HistoryModel(name)
    model=Predictor(net,'P0').cuda()
    for key in ('ym','ys','um','us','em','es'):
        getattr(model,key).copy_(torch.as_tensor(stats[key]))
    h,tape,target=encoded('train',model,learn)
    plans,rng=fit.sampling_plan(r.iloc[learn],seed,8000,False)
    plan_path=HERE/'weights'/('plan_'+str(seed)+('' if fold is None else f'_fold{fold}')+'.npz')
    if not plan_path.exists():
        np.savez_compressed(plan_path,learn=learn,**{f'{bs}_{kind}':a.cpu().numpy().astype('i4') for bs,entry in plans.items() for kind,a in zip(('indices','horizons'),entry[:2])})
    w=torch.tensor(stats['weights'],device='cuda',dtype=torch.float32)
    lr=torch.tensor(fit.schedule(1),device='cuda')
    opt=torch.optim.Adam(net.parameters(),lr=lr,fused=True,capturable=True)
    logs=[]
    probes=[]
    start=1
    if dest.exists():
        ck=torch.load(dest,map_location='cpu',weights_only=False)
        assert (ck['name'],ck['seed'],ck['fold'],ck['plan'])==(name,seed,fold,plan_path.name)
        with np.load(plan_path) as saved:
            assert np.array_equal(saved['learn'],learn)
            for bs,entry in plans.items():
                assert np.array_equal(saved[f'{bs}_indices'],entry[2])
                assert np.array_equal(saved[f'{bs}_horizons'],entry[1].cpu().numpy())
        net.load_state_dict(ck['network'])
        opt.load_state_dict(ck['optimizer'])
        lr=opt.param_groups[0]['lr']=opt.param_groups[0]['lr'].cuda()
        torch.set_rng_state(ck['cpu_rng'])
        torch.cuda.set_rng_state(ck['cuda_rng'])
        random.setstate(ck['python_rng'])
        np.random.set_state(ck['numpy_rng'])
        logs,probes,start=ck['logs'],ck['probes'],ck['step']+1
    for bs,(indices,_,_,first) in plans.items():
        lo=max(start-first,0)
        if lo>=len(indices): continue
        ix=torch.zeros(bs,device='cuda',dtype=torch.long)
        total=torch.zeros((),device='cuda')
        def update():
            opt.zero_grad(set_to_none=False)
            axes=(net(h[ix],tape[ix])-target[ix]).square().mean((0,1))
            loss=(axes*w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total.add_(loss.detach())
        for j in range(lo,len(indices)):
            k=first+j
            ix.copy_(indices[j])
            lr.fill_(fit.schedule(k))
            if name=='full' and k in (1,400,1600,3200,4800,6400,8000):
                for probe in range(4):
                    ids=indices[(j+probe)%len(indices)]
                    probes.append(dict(step=k,batch=probe,**gradients(net,net(h[ids],tape[ids]),target[ids],w)))
            if j==lo: update()
            elif j==lo+1:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph): update()
                graph.replay()
            else: graph.replay()
            if k%400==0:
                val=total.item()/400
                assert np.isfinite(val) and int(next(iter(opt.state.values()))['step'])==k
                logs.append(dict(step=k,loss=val,lr=fit.schedule(k)))
                total.zero_()
            if k in (3200,8000):
                ck=dict(name=name,seed=seed,fold=fold,step=k,stats=stats,network=net.state_dict(),optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),sampler_rng=rng,plan=plan_path.name,logs=logs,probes=probes)
                torch.save(ck,dest.with_suffix('.tmp'))
                dest.with_suffix('.tmp').replace(dest)
                pd.DataFrame(logs).to_csv(HERE/'results'/f'{tag}_log.csv',index=False)
                if stop_at_3200 and k==3200: return
        del graph
    with torch.inference_mode():
        model.eval()
        split='dev' if fold is None else 'train'
        ids=np.arange(len(roster('dev'))) if fold is None else np.flatnonzero(r.fold==fold)
        hist,control,_=encoded(split,model,ids)
        pred=torch.cat([net(x,y)*model.ys+model.ym for x,y in zip(hist.split(256),control.split(256))]).cpu().numpy()
        assert np.isfinite(pred).all()
        temporary=predictions.with_suffix('.tmp')
        with temporary.open('wb') as stream: np.save(stream,pred)
        temporary.replace(predictions)
    print(tag,'complete',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('names',nargs='+')
    args=parser.parse_args()
    fit.gpu()
    for name in args.names:
        if name=='resume_probe':
            train('full',17,stop_at_3200=True)
            train('full',17)
            continue
        if name=='folds':
            for fold in range(3): train('full',17,fold)
        else:
            for seed in SEEDS: train(name,seed)
