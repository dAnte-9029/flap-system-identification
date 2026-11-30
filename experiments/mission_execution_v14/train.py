"""Replay the V13 plan with joint state-space supervision and restartable Adam."""
import argparse
import random
from execution_model import StateModel,HistoryModel,torch
from train_history import encoded, Predictor, settings, fit
from execution_screen import HERE, extras, np, pd, roster, V13

def inputs(group):
    if group=='none': return [torch.empty(len(roster(s)),26,0,device='cuda') for s in ('train','dev')],{}
    xs=[]
    for split in ('train','dev'):
        act,aero=extras(split)
        x={'act':act,'aero':aero,'both':np.concatenate([act,aero],-1)}[group]
        if split=='train':
            valid=np.isfinite(x)
            n=valid.sum((0,1)).clip(1)
            mu=np.nansum(x,axis=(0,1),dtype='f8')/n
            sd=np.sqrt(np.nansum((x-mu)**2,axis=(0,1))/n)
            sd=np.where(sd<1e-4,1.,sd)
        xs.append(torch.as_tensor(np.nan_to_num((x-mu)/sd).astype('f4'),device='cuda'))
    return xs,dict(mean=mu.tolist(),scale=sd.tolist())

def run(kind,group,seed,features,normal):
    tag=f'{kind}_{group}_{seed}'
    ckpt=HERE/'weights'/f'{tag}.pt'
    output=HERE/'predictions'/f'{tag}.npy'
    if output.exists() and ckpt.exists():return
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    net=StateModel(kind,features[0].shape[-1])
    model=Predictor(net,'P0').cuda()
    r=roster('train')
    h,t,y=encoded('train',model,np.arange(len(r)))
    with torch.no_grad():
        torch.manual_seed(seed)
        ref=HistoryModel('full').cuda()
        base=ref(h[:8],t[:8])
        current=net(h[:8],t[:8],features[0][:8])
        init_diff=(current-base).abs().max().item()
        if kind!='adjacent': assert init_diff<1e-5,init_diff
    del ref
    stats=settings('D2')[0]
    w=torch.tensor(stats['weights'],device='cuda',dtype=torch.float32)
    lr=torch.tensor(fit.schedule(1),device='cuda')
    opt=torch.optim.Adam(net.parameters(),lr=lr,fused=True,capturable=True)
    plans,rng=fit.sampling_plan(r,seed,8000,False)
    with np.load(V13/'weights'/f'plan_{seed}.npz') as saved:
        for bs,(idx,horizon,ids,_) in plans.items():
            np.testing.assert_array_equal(ids,saved[f'{bs}_indices'])
            np.testing.assert_array_equal(horizon.cpu().numpy(),saved[f'{bs}_horizons'])
    logs=[]
    start=1
    if ckpt.exists():
        ck=torch.load(ckpt,map_location='cpu',weights_only=False)
        net.load_state_dict(ck['network'])
        opt.load_state_dict(ck['optimizer'])
        lr=opt.param_groups[0]['lr']=opt.param_groups[0]['lr'].cuda()
        logs,start=ck['logs'],ck['step']+1
        torch.cuda.set_rng_state(ck['cuda_rng'])
        torch.set_rng_state(ck['cpu_rng'])
    for bs,(indices,_,_,first) in plans.items():
        lo=max(0,start-first)
        if lo>=len(indices):continue
        ix=torch.zeros(bs,device='cuda',dtype=torch.long)
        total=torch.zeros((),device='cuda')
        def update():
            opt.zero_grad(set_to_none=False)
            pred=net(h[ix],t[ix],features[0][ix])
            loss=((pred-y[ix]).square().mean((0,1))*w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total.add_(loss.detach())
        for j in range(lo,len(indices)):
            k=first+j
            ix.copy_(indices[j])
            lr.fill_(fit.schedule(k))
            if j==lo:update()
            elif j==lo+1:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):update()
                graph.replay()
            else:graph.replay()
            if k%400==0:
                loss=total.item()/400
                assert np.isfinite(loss) and int(next(iter(opt.state.values()))['step'])==k
                logs.append(dict(step=k,loss=loss,lr=fit.schedule(k)))
                total.zero_()
            if k in (3200,8000):
                torch.save(dict(kind=kind,group=group,seed=seed,step=k,stats=stats,extra_stats=normal,
                                optimizer=opt.state_dict(),network=net.state_dict(),plan=f'plan_{seed}.npz',
                                sampler_rng=rng,cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                                logs=logs,init_diff=init_diff,parameters=sum(p.numel() for p in net.parameters())),ckpt.with_suffix('.tmp'))
                ckpt.with_suffix('.tmp').replace(ckpt)
                pd.DataFrame(logs).to_csv(HERE/'results'/f'{tag}_log.csv',index=False)
        del graph
    with torch.inference_mode():
        h,t,_=encoded('dev',model,np.arange(len(roster('dev'))))
        pred=torch.cat([net(x,u,f)*model.ys+model.ym for x,u,f in zip(h.split(256),t.split(256),features[1].split(256))])
        assert pred.isfinite().all()
        with output.with_suffix('.tmp').open('wb') as stream: np.save(stream,pred.cpu().numpy())
        output.with_suffix('.tmp').replace(output)
    print(tag,'complete',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['none','act','aero','both'])
    p.add_argument('kinds',nargs='+',choices=['capacity','direct','fusion','adjacent'])
    args=p.parse_args()
    fit.gpu()
    xs,normal=inputs(args.group)
    for kind in args.kinds:
        for seed in (17,23,42):run(kind,args.group,seed,xs,normal)
