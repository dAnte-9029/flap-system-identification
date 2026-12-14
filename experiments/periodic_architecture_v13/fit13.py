"""V3 update semantics, atomic epoch boundary resume and paired batch checks."""
from models13 import *
import time
from evaluate12 import validate
from train_member import save

def fit(uid):
    m,v,s=uid.split('_')
    seed=int(s)
    gpu=study.physical_gpu(m,seed)
    row=pd.read_csv(RES/f'initial{gpu}.csv').set_index('id').loc[uid]
    baseline=pd.read_csv(RES/f'baseline{gpu}.csv').set_index('id').loc[row.reference]
    gpu=int(os.environ.get('V13_DEVICE',baseline.gpu))
    uuid=baseline.source_uuid if gpu==0 else baseline.uuid
    torch.cuda.set_device(gpu)
    assert str(torch.cuda.get_device_properties(gpu).uuid)==uuid
    device=torch.device('cuda',gpu)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    folder=LOCAL/uid
    folder.mkdir(exist_ok=True)
    assert not (folder/'done.json').exists()
    def load(part):return [torch.tensor(t,device=device) for t in model_data.inputs(part,'C1',100)]
    train,val=load('train'),load('validation')
    flights=pd.read_parquet(study.CACHE/'validation/windows.parquet').flight.to_numpy()
    net=construct(m,v,seed,*[torch.tensor(x,device=device) for x in model_data.stats('C1')]).to(device)
    assert state_hash(net)==row.initial
    start_param=next(net.parameters()).detach().clone()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001,fused=True)
    gen=torch.Generator(device=device).manual_seed(seed)
    resume=folder/'resume.pt'
    rows=[]
    best=None
    offset=0
    restarts=[]
    if resume.exists():
        snap=torch.load(resume,map_location=device,weights_only=True)
        assert snap['id']==uid and snap['initial']==row.initial
        net.load_state_dict(snap['state'])
        opt.load_state_dict(snap['optimizer'])
        gen.set_state(snap['gen'].cpu())
        torch.set_rng_state(snap['cpu'].cpu())
        torch.cuda.set_rng_state(snap['gpu'].cpu())
        rows,best=snap['rows'],snap['best']
        restarts=snap['restarts']+[len(rows)]
        offset=rows[-1]['seconds']
        assert len(rows)*41==rows[-1]['updates']==next(iter(opt.state.values()))['step'].item()
        assert [r['batch'] for r in rows]==row.epochs.split()[:len(rows)]
        print('resume',uid,restarts)
    static=[x[:256].clone() for x in train]
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        model_data.native_loss(net,static).mean().backward()
    opt.zero_grad(set_to_none=True)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss=model_data.native_loss(net,static).mean()
        loss.backward()
    start=time.monotonic()
    for epoch in range(len(rows)+1,145):
        opt.param_groups[0]['lr']=study.rate(epoch)
        ix=torch.randperm(10383,generator=gen,device=device)
        ix=torch.cat([ix,ix[:113]])
        batch=hashlib.sha256(ix.cpu().numpy().tobytes()).hexdigest()
        assert batch==row.epochs.split()[epoch-1]
        losses=[]
        for sel in ix.split(256):
            for buf,arr in zip(static,train):torch.index_select(arr,0,sel,out=buf)
            graph.replay()
            norm=nn.utils.clip_grad_norm_(net.parameters(),5.)
            if not bool(torch.isfinite(loss)&torch.isfinite(norm)):raise FloatingPointError(uid)
            opt.step()
            losses.append(loss.item())
        net.eval()
        score=validate(net,val,flights)
        net.train()
        delta=(next(net.parameters())-start_param).detach().abs().max().item()
        assert delta>0 and np.isfinite(score)
        rows.append(dict(member=uid,epoch=epoch,updates=epoch*41,training=float(np.mean(losses)),validation=score,
                    lr=study.rate(epoch),parameter_delta=delta,seconds=offset+time.monotonic()-start,batch=batch))
        if best is None or score<best['score']:
            best=dict(state=deepcopy(net.state_dict()),score=score,epoch=epoch)
        save(dict(id=uid,initial=row.initial,state=net.state_dict(),optimizer=opt.state_dict(),gen=gen.get_state(),
                  cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),rows=rows,best=best,restarts=restarts),resume)
        if epoch==1 or epoch%8==0:print(uid,rows[-1],flush=True)
    assert best['epoch']==np.argmin([r['validation'] for r in rows])+1
    assert all(item['step'].item()==5904 for item in opt.state.values())
    pd.DataFrame(rows).to_csv(RES/(uid+'.csv'),index=False)
    info=dict(member=uid,updates=5904,parameters=int(row.parameters),gpu=gpu,uuid=uuid,
              seconds=rows[-1]['seconds'],restarts=restarts,initial=row.initial,order=row.order)
    for label,ck in [('last',dict(state=net.state_dict(),epoch=144,score=rows[-1]['validation'])),('best',best)]:
        file=folder/(label+'.pt')
        save(ck,file)
        net.load_state_dict(ck['state'])
        net.eval()
        replay=validate(net,val,flights)
        np.testing.assert_allclose(replay,ck['score'],atol=2e-5,rtol=.0005)
        info.update({label+'_sha':digest(file),label+'_loss':ck['score'],label+'_epoch':ck['epoch'],label+'_replay':replay})
    torch.set_float32_matmul_precision('highest')
    np.save(folder/'path.npy',forecast(net,val[0].cpu().numpy(),val[2].cpu().numpy(),device))
    info['path_sha']=digest(folder/'path.npy')
    dump(folder/'done.json',info)
    print(info)
