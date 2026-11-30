"""Fixed-budget training on GPU0. Each checkpoint includes Adam, sampler recipe and RNG."""
import argparse
import time
import gc
import math
from scoring import *
from data import rows,load
from model import rate

def sampling_plan(r,seed,steps,balanced):
    rng=torch.Generator().manual_seed(seed)
    if balanced:
        perflight=r.groupby(['date','flight']).idx.transform('size')
        nf=r.groupby('date').flight.transform('nunique')
        cdf=np.cumsum(1/(r.date.nunique()*nf*perflight).to_numpy());cdf[-1]=1.
    plans={};counts=np.zeros(len(r),dtype=np.int64)
    for lo,hi,bs in [(1,min(steps,3200),32),(3201,steps,128)]:
        if hi<lo:continue
        ids=[];horiz=[]
        for _ in range(lo,hi+1):
            if balanced:idx=torch.from_numpy(np.searchsorted(cdf,torch.rand(bs,generator=rng,dtype=torch.float64).numpy()))
            else:idx=torch.randint(len(r),(bs,),generator=rng)
            ids.append(idx);horiz.append(torch.randint(1,51,(bs,),generator=rng))
        ids=torch.stack(ids)
        plans[bs]=(ids.cuda(),torch.stack(horiz).cuda(),ids.numpy(),lo)
    return plans,rng.get_state()

def jobs():
    for n in ['M5','Transformerphase']:yield ('D1',n,'S2' if n=='M5' else 'S0')
    for n in ['M5','Transformerphase','Transformer','M5plain','GRU','TCN','AngTanh','M6']:yield ('D2',n,'S0')
    yield ('D2','M5','S2')
    yield ('balanced','M5','S0')
    for n in ['M5','Transformerphase']:yield ('mixed',n,'S0')

def path(tag,k):return HERE/'weights'/f'{tag}_{k}.pt'

def training(arm,name,schedule,seed,steps,b,r,bv,rv,args,resume=True):
    stat,clk=settings(arm);mixed=arm=='mixed'
    tag=f'{arm}_{name}_{schedule}_{seed}'
    end_file=OUT/'evaluation'/(tag+f'_{steps}_cost.csv')
    if end_file.exists() and path(tag,steps).exists():return
    torch.manual_seed(seed);net=make(name,mixed).cuda()
    lr=tensor(np.float32(rate(1,schedule)));opt=torch.optim.Adam(net.parameters(),lr=lr,fused=True,capturable=True)
    x,tape=map(tensor,tapes(b,stat,clk,name,mixed));w=tensor(np.array(stat['weights'],dtype='f4'))
    plans,gen_state=sampling_plan(r,seed,steps,arm=='balanced')
    sample_sha=hashlib.sha256(b''.join(v[2].astype('<i8').tobytes() for v in plans.values())).hexdigest()
    counts=np.zeros(len(r),dtype=np.int64);first=1;elapsed=0.;logs=[];shares=[]
    preview=np.concatenate([g.index.to_numpy()[np.linspace(0,len(g)-1,min(12,len(g)),dtype=int)]
                            for _,g in rv[rv['mode']==3].groupby(['date','flight'])])
    qargs=[x0[preview] for x0 in args]
    deploy=Deploy(net,name,arm,stat,clk).cuda()
    yval=tensor(bv['y'][preview,26:]);scale=tensor(np.array(stat['ys'],dtype='f4'))
    checkpoints={1600,3200,steps}|({4800} if mixed else set())
    full={3200,steps}|({4800} if mixed else set())
    saved=[k for k in checkpoints if path(tag,k).is_file()] if resume else []
    if saved:
        ck=torch.load(path(tag,max(saved)),map_location='cuda:0',weights_only=False)
        assert ck['sample_sha']==sample_sha and ck['tag']==tag
        net.load_state_dict(ck['network']);opt.load_state_dict(ck['optimizer'])
        lr=opt.param_groups[0]['lr']
        torch.set_rng_state(ck['cpu_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
        elapsed=ck['train_s'];counts=ck['counts'];logs=ck['logs'];shares=ck['shares'];first=max(saved)+1
        for k in sorted(full&set(saved)):
            ename=tag+f'_{k}'
            if not (OUT/'evaluation'/(ename+'_cost.csv')).is_file():
                c=torch.load(path(tag,k),map_location='cpu',weights_only=False)
                net.load_state_dict(c['network']);m,fr,tm=evaluate_model(deploy,bv,rv,name,seed,arm,schedule,k,args)
                write(ename,m,fr,[tm])
        net.load_state_dict(ck['network']);del ck
    for bs,(ii,kk,ids,base) in plans.items():
        low=max(first,base);high=base+len(ids)-1
        if low>high:continue
        inp=torch.zeros(bs,dtype=torch.long,device='cuda');offset=inp.clone()
        seq=torch.arange(26,device='cuda');ar=torch.arange(bs,device='cuda')
        accum=torch.zeros(11,device='cuda');graph=None
        def update():
            opt.zero_grad(set_to_none=False)
            xb=x[inp]
            z=net(xb[:,:26],tape[inp])
            axes=(z[:,:,:8]-xb[:,26:,:8]).square().mean((0,1));physical=(axes*w).mean()
            latent=physical.new_zeros(())
            if name in LATENT:
                teacher=net.encode(xb[ar[:,None],offset[:,None]+seq])
                latent=(z[ar,offset-1,8:]-teacher).square().mean()
            objective=physical+.1*latent
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            accum.add_(torch.cat([objective.detach()[None],physical.detach()[None],latent.detach()[None],axes.detach()]))
        net.train();torch.cuda.synchronize();start=time.monotonic();block=0
        for step in range(low,high+1):
            inp.copy_(ii[step-base]);offset.copy_(kk[step-base]);lr.fill_(rate(step,schedule))
            if step==low:update()
            elif step==low+1:
                torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):update()
                graph.replay()
            else:graph.replay()
            block+=1
            if step%400:continue
            torch.cuda.synchronize();elapsed+=time.monotonic()-start
            st=step-base;counts+=np.bincount(ids[st-block+1:st+1].ravel(),minlength=len(r))
            vals=accum.cpu().numpy()/block
            assert np.isfinite(vals).all(),(tag,step,vals)
            assert int(next(iter(opt.state.values()))['step'].item())==step,(tag,step)
            with torch.inference_mode():
                deploy.eval()
                preds=torch.cat([deploy(*[a[i:i+128] for a in qargs]) for i in range(0,len(preview),128)])
                err=preds-yval
                devloss=((err/scale).square().mean((0,1))*w).mean().item()
                devv=err[:,:,2:5].square().sum(2).mean().sqrt().item()
                devw=err[:,:,5:].square().sum(2).mean().sqrt().item()
            net.train()
            logs.append(dict(tag=tag,step=step,train_s=elapsed,samples=int(counts.sum()),unique=int((counts>0).sum()),
                             lr=rate(step,schedule),objective=vals[0],physical=vals[1],latent=vals[2],
                             dev_physical=devloss,dev_v=devv,dev_w=devw,**dict(zip(AXES,vals[3:]))))
            pd.DataFrame(logs).to_csv(HERE/'logs'/(tag+'.csv'),index=False)
            if step in checkpoints:
                count_table=r[['date','flight']].assign(draws=counts).groupby(['date','flight']).draws.agg(['sum','count']).reset_index()
                shares.extend(count_table.assign(step=step).to_dict('records'))
                tmp=path(tag,step).with_suffix('.tmp')
                torch.save(dict(tag=tag,step=step,seed=seed,network=net.state_dict(),optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state(),sampler_final_rng=gen_state,sample_sha=sample_sha,counts=counts,train_s=elapsed,
                       stats=stat,clock=clk,arm=arm,model=name,schedule=schedule,logs=logs,shares=shares),tmp)
                tmp.replace(path(tag,step))
            if step in full:
                m,fr,tm=evaluate_model(deploy,bv,rv,name,seed,arm,schedule,step,args);write(tag+f'_{step}',m,fr,[tm]);net.train()
            if step in checkpoints:print(tag,step,round(elapsed,2),int((counts>0).sum()),flush=True)
            accum.zero_();block=0;torch.cuda.synchronize();start=time.monotonic()
        del graph
    pd.DataFrame(shares).to_csv(HERE/'logs'/(tag+'_sampling.csv.gz'),index=False)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm');parser.add_argument('--model');parser.add_argument('--seed',type=int)
    a=parser.parse_args();gpu()
    assert (OUT/'baseline_check.json').is_file()
    cfg=json.loads((OUT/'split.json').read_text())
    for d in [HERE/'weights',HERE/'logs']:d.mkdir(exist_ok=True)
    bv,rv=dev();args=input_args(bv);allr=rows();current=None
    for arm,name,sc in jobs():
        if (a.arm and arm!=a.arm) or (a.model and a.model!=name):continue
        mixed=arm=='mixed'
        if current!=mixed:
            sel=allr[allr.split=='train']
            if not mixed:sel=sel[sel['mode']==3]
            b,r=load(sel);current=mixed
        for seed in ([a.seed] if a.seed else SEEDS):
            training(arm,name,sc,seed,cfg['mixed_long_steps' if mixed else 'mission_long_steps'],b,r,bv,rv,args)
            gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
