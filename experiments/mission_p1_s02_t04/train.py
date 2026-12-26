from design import *
import time, math, os, sys

def capture(n,net,data,b):
    idx = torch.arange(b,device='cuda')
    def compute():
        net.zero_grad(set_to_none=True)
        *inputs,y = [a[idx] for a in data]
        v = net(*inputs)
        loss,axis = objective(n,v-y)
        e = (v.detach()-y).square()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(),C['clip'])
        return torch.stack([loss.detach(),e[:,:10].detach().mean(),e[:,10:25].detach().mean(),
                            e[:,25:].detach().mean(),norm,*axis.detach().unbind()])
    for _ in range(3):
        ref = compute()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        metrics = compute()
    params = list(net.parameters())
    grads = [q.grad for q in params]
    rng = torch.cuda.get_rng_state()
    ref = compute()
    expected = [q.grad for q in params]
    torch.cuda.set_rng_state(rng)
    for q,g in zip(params,grads):
        q.grad = g
    graph.replay()
    torch.testing.assert_close(metrics,ref,atol=2e-5,rtol=2e-4)
    for g,r in zip(grads,expected):
        torch.testing.assert_close(g,r,atol=2e-5,rtol=2e-4)
    return graph,idx,metrics


def train(n,f,s,m,lock):
    path = O/f'{n}-{f}-{s}'
    if (path/'done.json').exists():
        return
    path.mkdir(exist_ok=True)
    checkpoint = path/'state.pt'
    if (path/'fault.pt').exists():
        raise RuntimeError('inspect numerical fault')
    start = time.perf_counter()
    c = lock[str(f)]
    i = m.positions(f,'train',m.keys(f,'train'))
    a = stream(f,s)
    assert t.digest(m.rows.iloc[i])==c['keys'] and digest(a)==c['streams'][str(s)]['sha256']
    ids = torch.from_numpy(a).cuda()
    target = (m.labels(m.index[i])-c['center'][2:])/c['state_scale'][2:]
    data = (*features(n,m.y[i],m.u[i],m.phase[i],c,device='cuda',coef=m.coef[i]),
            torch.tensor(target,dtype=torch.float32,device='cuda'))
    assert all(z.isfinite().all() for z in data)
    net = model(n,s)
    init = digest(torch.cat([q.detach().flatten() for q in net.parameters()]).numpy())
    assert net.initial==c['initial'][str(s)]
    net.cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.001,betas=tuple(C['adamw']),
                            weight_decay=C['decay'],fused=True)
    step,offset,elapsed,records,times = 0,0,0.,[],[]
    torch.cuda.manual_seed(s)
    rng = torch.cuda.get_rng_state()
    if checkpoint.exists():
        state = torch.load(checkpoint,map_location='cpu',weights_only=False)
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        step,offset,elapsed,records,times,rng = [state[k] for k in
                    ('step','offset','elapsed','records','times','rng')]
        assert offset==min(step,3200)*32+max(step-3200,0)*128 and len(records)==step
        torch.set_rng_state(state['cpu_rng'])
    peak = C['peak']
    end = 0
    for count,b in C['stages']:
        end += count
        if step>=end:
            continue
        torch.cuda.reset_peak_memory_stats()
        graph,idx,metrics = capture(n,net,data,b)
        torch.cuda.set_rng_state(rng)
        tick = time.perf_counter()
        while step<end:
            k = step+1
            lr = peak*(k/400 if k<=400 else .01+.495*(1+math.cos(math.pi*(k-400)/7600)))
            opt.param_groups[0]['lr'] = lr
            idx.copy_(ids[offset:offset+b])
            graph.replay()
            r = metrics.tolist()
            if not all(map(math.isfinite,r)):
                torch.save(dict(k=k,r=r,model=net.state_dict()),path/'fault.pt')
                raise FloatingPointError((path,k,r))
            opt.step()
            step,offset = k,offset+b
            records.append(r)
            if step%400==0:
                torch.cuda.synchronize()
                seconds = time.perf_counter()-tick
                times.append([step,b,seconds,torch.cuda.max_memory_allocated()/2**20])
                rng = torch.cuda.get_rng_state()
                assert all(q.isfinite().all() for q in net.parameters())
                torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),step=step,offset=offset,
                                elapsed=elapsed+time.perf_counter()-start,records=records,times=times,
                                rng=rng,cpu_rng=torch.get_rng_state()),path/'pending.pt')
                os.replace(path/'pending.pt',checkpoint)
                print(path.name,step,round(seconds*2.5,3),'ms',r[0],flush=True)
                tick = time.perf_counter()
        del graph,idx,metrics
    assert step==8000 and offset==716800
    r = np.array(records)
    info = dict(model=n,fold=f,seed=s,updates=step,windows=offset,init=init,stream=digest(a),
                gpu=torch.cuda.current_device(),seconds=elapsed+time.perf_counter()-start,
                clipped=(r[:,4]>1).mean(),common_init=net.initial,
                params=sum(q.numel() for q in net.parameters()),loss=r[:,0].mean())
    np.testing.assert_allclose(r[:,0],r[:,5:].sum(1),atol=2e-6,rtol=1e-5)
    info.update(dict(zip(t.axes,r[:,5:].mean(0))))
    for key,val in zip(['final400','near','mid','far'],r[-400:,:4].mean(0)):
        info[key] = val
    for b in (32,128):
        blocks = [z for z in times if z[1]==b][1:]
        sec = np.mean([z[2] for z in blocks])/400
        info.update({f'ms{b}':sec*1000,f'wps{b}':b/sec,f'MiB{b}':max(z[3] for z in blocks)})
    with (path/'done.json').open('x') as fp:
        json.dump(info,fp)


if __name__=='__main__':
    gpu = int(sys.argv[1])
    torch.cuda.set_device(gpu)
    m = t.Mission()
    lock = json.loads((D/'lock.json').read_text())
    queue = members
    with torch.cuda.stream(torch.cuda.Stream()):
        for n,f,s in queue:
            path = O/f'{n}-{f}-{s}'
            if (path/'done.json').exists():
                continue
            import fcntl
            with (O/(path.name+'.lock')).open('a') as handle:
                try:
                    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                train(n,f,s,m,lock)
