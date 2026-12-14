from loss14 import *
import time, math
from train_member import save

def train(m,s,gpu):
    ident=f'{m}_{s}'
    out=O/ident;folder=C/ident
    for f in [out,folder]:f.mkdir(exist_ok=True)
    resume=folder/'resume.pt'
    if (out/'done.json').exists():return
    ref=weights().loc[f'{m}_C1_{s}_n100']
    cfg=json.loads(Path(ref.path).with_name('config.json').read_text())
    assert gpu==study.physical_gpu(m,s)==cfg['gpu']
    torch.cuda.set_device(gpu);device=torch.device('cuda',gpu)
    assert str(torch.cuda.get_device_properties(device).uuid)==cfg['uuid']==ref.device_uuid
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    torch.manual_seed(s)
    def load(p):return [torch.tensor(x,device=device) for x in data(p)]
    tr=load('train');va=load('validation')
    flight=pd.read_parquet(study.CACHE/'validation/windows.parquet').flight.to_numpy()
    mean,scale=[torch.tensor(x,device=device) for x in model_data.stats('C1')]
    net=model_data.ExplicitPredictor(m,mean,scale).to(device)
    assert sum(p.numel() for p in net.parameters())==cfg['parameters']==ref.parameters
    torch.manual_seed(s)
    initial=state_hash(net)
    assert state_hash(model_data.ExplicitPredictor(m,mean,scale))==initial
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001,fused=True)
    gen=torch.Generator(device=device).manual_seed(s)
    order=list(batches(s,device))
    orderhash=hashlib.sha256(torch.stack(order).cpu().numpy().tobytes()).hexdigest()
    rows=[];best=joint=math.inf
    def restore():
        x=torch.load(resume,map_location=device,weights_only=True)
        net.load_state_dict(x['state']);opt.load_state_dict(x['optimizer']);gen.set_state(x['gen'].cpu())
        return x['rows'],x['best'],x['joint']
    if resume.exists():rows,best,joint=restore()
    static=[x[:256].clone() for x in tr]
    def update(sel):
        for x,y in zip(static,tr):torch.index_select(y,0,sel,out=x)
    def backward():
        r,a=terms(net,static);r=r.mean();a=a.mean();(r+a).backward()
        return torch.stack((r,a))
    def grads():return torch.cat([p.grad.flatten() for p in net.parameters()])
    start=time.monotonic()
    for _ in range(2):
        opt.zero_grad(set_to_none=True);backward()
    opt.zero_grad(set_to_none=True)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):loss=backward()
    if not rows:
        import copy
        twin=copy.deepcopy(net)
        checks=[]
        for sel in order[0][:512].split(256):
            update(sel);graph.replay()
            r,a=terms(twin,static)
            def gradient(x):
                return torch.cat([p.flatten() for p in torch.autograd.grad(x.mean(),twin.parameters(),retain_graph=True)])
            gr,ga=gradient(r),gradient(a)
            g=gradient(r+a)
            torch.testing.assert_close(loss,torch.stack([r.mean(),a.mean()]),atol=2e-5,rtol=5e-4)
            torch.testing.assert_close(grads(),g,atol=2e-5,rtol=5e-4)
            assert ga.norm()>0
            checks.append([gr.norm().item(),ga.norm().item(),(grads()-g).abs().max().item()])
        dump(out/'config.json',dict(reference=cfg,initial=initial,batches=orderhash,grad_raw_avg_graph_error=checks,
            code={f.name:digest(f) for f in [D/'fit14.py',D/'loss14.py',D/'base14.py']},torch=str(torch.__version__)))
    offset=rows[-1]['seconds'] if rows else 0
    param=next(net.parameters())
    original=param.detach().clone()
    for epoch in range(len(rows)+1,145):
        opt.param_groups[0]['lr']=study.rate(epoch)
        ix=torch.randperm(10383,generator=gen,device=device);ix=torch.cat([ix,ix[:113]])
        assert torch.equal(ix,order[epoch-1])
        values=[]
        for j,sel in enumerate(ix.split(256)):
            update(sel);graph.replay()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            if not bool(torch.isfinite(loss).all()&torch.isfinite(norm)):raise FloatingPointError
            opt.step();values.append([*loss.tolist(),norm.item()])
            if epoch==1 and j==0:
                delta=(param.detach()-original).abs().max().item()
                assert delta>0
                print(ident,'first',delta,values[-1],flush=True)
                dump(out/'first.json',dict(delta=delta,loss_norm=values[-1]))
        with torch.no_grad():
            net.eval()
            scores=np.concatenate([torch.stack(terms(net,[x[i:i+256] for x in va]),1).cpu().numpy() for i in range(0,len(flight),256)])
            net.train()
        def val(x):return float(pd.Series(x).groupby(flight).mean().mean())
        score=val(scores[:,0]);both=val(scores.sum(1))
        assert np.isfinite([score,both]).all()
        raw,avg,norm=np.mean(values,0)
        rows.append(dict(epoch=epoch,updates=41*epoch,lr=study.rate(epoch),raw=float(raw),avg=float(avg),norm=float(norm),
                         validation=score,joint=both,seconds=time.monotonic()-start+offset))
        ck=dict(epoch=epoch,score=score,joint=both,state=net.state_dict())
        if score<best:best=score;save(ck,folder/'raw.pt')
        if both<joint:joint=both;save(ck,folder/'joint.pt')
        if epoch==144:save(ck,folder/'last.pt')
        save(dict(rows=rows,state=net.state_dict(),optimizer=opt.state_dict(),gen=gen.get_state(),best=best,joint=joint),resume)
        if epoch==1:
            before=state_hash(net)
            assert restore()==(rows,best,joint) and state_hash(net)==before
        pd.DataFrame(rows).to_csv(out/'curve.csv',index=False)
        if epoch%8==0 or epoch==1:print(ident,rows[-1],flush=True)
    dump(out/'done.json',{name:[torch.load(folder/(name+'.pt'),map_location='cpu',weights_only=True)['epoch'],digest(folder/(name+'.pt'))] for name in ['raw','joint','last']})
if __name__=='__main__':
    gpu=int(sys.argv[1])
    for s in SEEDS:
        for m in nets:
            if study.physical_gpu(m,s)==gpu:train(m,s,gpu)
