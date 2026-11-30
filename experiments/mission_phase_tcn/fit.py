"""Paired fixed-budget training and continuation of frozen round-10 Adam states."""
import argparse
import json
import hashlib
import math
import time
from phase_tcn import *

def schedule(k):
    if k<=4800:
        return rate(k,'S0')
    return .00001+.00009*(1+math.cos(math.pi*(k-4801)/3199))/2

def evaluate(model,name,seed,k,b,r,args):
    records,bands,cost=evaluate_model(model,b,r,name,seed,arm(name),'S0',k,args)
    for suffix,values in [('metrics',records),('bands',bands),('cost',[cost])]:
        pd.DataFrame(values).to_csv(RESULT/f'{name}_{seed}_{k}_{suffix}.csv.gz',index=False)

def verify_init(seed,args):
    torch.manual_seed(seed)
    old=make('TCN').cuda().eval()
    base=old.state_dict()
    prepared=[]
    for name in VARIANTS:
        torch.manual_seed(seed)
        model=Predictor(network(name),name).cuda().eval()
        assert sum(p.numel() for p in model.net.parameters())==23896
        assert all(torch.equal(v,model.net.state_dict()[k]) for k,v in base.items())
        assert torch.count_nonzero(model.net.phase.weight)==0
        with torch.no_grad():
            hist,tape=model.encode_inputs(*args)
            result=model(*args)
            diff=(result-(old(hist,tape[:,:,:3])*model.ys+model.ym)).abs().max().item()
            assert diff==0
            prepared.append(dict(seed=seed,model=name,parameters=23896,init_diff=diff,
                                 F1=float(tape[:,:,3:5].abs().max()),F2=float(tape[:,:,5:7].abs().max())))
    return prepared

def fit(name,seed,end,b,r,bv,rv,args):
    torch.manual_seed(seed)
    model=Predictor(network(name),name).cuda()
    net=model.net
    lr=tensor(np.float32(schedule(1)))
    opt=torch.optim.Adam(net.parameters(),lr=lr,capturable=True,fused=True)
    stats,clock=settings(arm(name))
    w=tensor(np.asarray(stats['weights'],dtype='f4'))
    with torch.no_grad():
        h,tape=model.encode_inputs(*input_args(b))
        target=(tensor(b['y'][:,26:])-model.ym)/model.ys
    plans,rng=sampling_plan(r,seed,end,False)
    counts=np.zeros(len(r),np.int64)
    if end==8000 and not checkpoint(name,seed,4800).is_file():
        raise FileNotFoundError(f'Missing 4800-step parent for {name} seed {seed}')
    remaining=[3200,4800] if end==4800 else [5600,6400,7200,8000]
    start=1
    elapsed=0.
    logs=[]
    prefix=np.concatenate([v[2].ravel() for v in plans.values()])
    digest=lambda n:hashlib.sha256(prefix[:n].astype('<i8').tobytes()).hexdigest()
    original=torch.load(V10/'weights'/f'D2_TCN_S0_{seed}_4800.pt',map_location='cpu',weights_only=False)
    assert digest(307200)==original['sample_sha']
    completed=[k for k in ([4800] if end>4800 else [])+remaining if checkpoint(name,seed,k).exists()]
    if completed:
        k=max(completed)
        ck=torch.load(checkpoint(name,seed,k),map_location='cuda:0',weights_only=False)
        net.load_state_dict(ck['network']);opt.load_state_dict(ck['optimizer']);lr=opt.param_groups[0]['lr']
        counts=ck['counts'];elapsed=ck['train_s'];logs=ck['logs']
        assert digest(counts.sum())==ck['sample_sha']
        torch.set_rng_state(ck['cpu_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
        if not (RESULT/f'{name}_{seed}_{k}_cost.csv.gz').exists():
            evaluate(model,name,seed,k,bv,rv,args)
        start=k+1
    for bs,(indices,_,ids,base) in plans.items():
        low=max(start,base);high=base+len(ids)-1
        if low>high:continue
        ix=torch.zeros(bs,dtype=torch.long,device='cuda')
        accum=torch.zeros(9,device='cuda')
        def update():
            opt.zero_grad(set_to_none=False)
            pred=net(h[ix],tape[ix])
            axes=(pred-target[ix]).square().mean((0,1))
            loss=(axes*w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            accum.add_(torch.cat([loss.detach()[None],axes.detach()]))
        net.train();torch.cuda.synchronize();ts=time.monotonic()
        for k in range(low,high+1):
            ix.copy_(indices[k-base]);lr.fill_(schedule(k))
            if k==low:update()
            elif k==low+1:
                torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):update()
                graph.replay()
            else:graph.replay()
            if k%400:continue
            torch.cuda.synchronize();elapsed+=time.monotonic()-ts
            counts+=np.bincount(ids[k-base-399:k-base+1].ravel(),minlength=len(r))
            values=accum.cpu().numpy()/400
            assert np.isfinite(values).all() and int(next(iter(opt.state.values()))['step'])==k
            logs.append(dict(step=k,lr=schedule(k),samples=int(counts.sum()),train_s=elapsed,
                             physical=values[0],**dict(zip(AXES,values[1:]))))
            pd.DataFrame(logs).to_csv(HOME_DIR/'logs'/f'{name}_{seed}.csv',index=False)
            if k in remaining:
                path=checkpoint(name,seed,k);tmp=path.with_suffix('.tmp')
                torch.save(dict(network=net.state_dict(),optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),sampler_plan_final_rng=rng,sample_sha=digest(counts.sum()),
                    counts=counts,logs=logs,train_s=elapsed,step=k,seed=seed,model=name,stats=stats,clock=clock),tmp)
                tmp.replace(path)
                evaluate(model,name,seed,k,bv,rv,args)
                print(name,seed,k,round(elapsed,2),flush=True)
            model.train();accum.zero_();torch.cuda.synchronize();ts=time.monotonic()
        del graph

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('models',nargs='+',choices=[*VARIANTS,'TransformerD1','TransformerD2'])
    parser.add_argument('--end',type=int,choices=(4800,8000),default=4800)
    a=parser.parse_args();gpu()
    b,r=dataset('train');bv,rv=dataset('dev');args=input_args(bv)
    checks=[x for seed in SEEDS for x in verify_init(seed,[i[:8] for i in args])]
    pd.DataFrame(checks).to_csv(RESULT/'initialization.csv',index=False)
    for name in a.models:
        for seed in SEEDS:fit(name,seed,a.end,b,r,bv,rv,args)

if __name__=='__main__':main()
