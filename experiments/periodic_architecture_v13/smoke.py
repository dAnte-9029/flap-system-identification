from models13 import *
import time, shutil

def trial(m,v,device,data):
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(17)
    net=construct(m,v,17,*map(torch.tensor,model_data.stats('C1'))).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001,fused=True)
    static=[t[:256].clone() for t in data]
    def eager():
        opt.zero_grad(set_to_none=True)
        loss=model_data.native_loss(net,static).mean()
        loss.backward()
        return loss
    eager()
    eager()
    opt.zero_grad(set_to_none=True)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss=model_data.native_loss(net,static).mean()
        loss.backward()
    def step():
        graph.replay()
        norm=nn.utils.clip_grad_norm_(net.parameters(),5.)
        assert torch.isfinite(norm)
        opt.step()
        return loss.item()
    def gradients():
        return torch.cat([p.grad.flatten() for p in net.parameters()])
    values=[]
    for i in [0,256]:
        for t,z in zip(static,data):t.copy_(z[i:i+256])
        graph.replay()
        saved=[p.grad for p in net.parameters()]
        expected=gradients()
        ref=eager()
        torch.testing.assert_close(loss,ref,atol=2e-5,rtol=.0005)
        torch.testing.assert_close(expected,gradients(),atol=2e-5,rtol=.0005)
        for p,g in zip(net.parameters(),saved):p.grad=g
        values.append(loss.item())
    assert values[0]!=values[1]
    step()
    path=LOCAL/'smoke'/(m+v+'.pt')
    path.parent.mkdir(exist_ok=True)
    torch.save((net.state_dict(),opt.state_dict(),torch.cuda.get_rng_state()),path)
    start=time.monotonic()
    for _ in range(10):step()
    torch.cuda.synchronize()
    duration=(time.monotonic()-start)/10
    goal=torch.cat([p.detach().flatten() for p in net.parameters()])
    state,optimizer,rng=torch.load(path,map_location=device,weights_only=True)
    net.load_state_dict(state)
    opt.load_state_dict(optimizer)
    torch.cuda.set_rng_state(rng.cpu())
    for _ in range(10):step()
    actual=torch.cat([p.detach().flatten() for p in net.parameters()])
    torch.testing.assert_close(goal,actual,atol=2e-5,rtol=.0005)
    return dict(model=m,variant=v,ms=1000*duration,peak_MB=torch.cuda.max_memory_allocated()/1e6,
                resume_max=(goal-actual).abs().max().item(),loss1=values[0],loss2=values[1])

def smoke():
    torch.cuda.set_device(1)
    torch.set_float32_matmul_precision('high')
    data=[torch.tensor(x[:512],device='cuda:1') for x in model_data.inputs('train','C1',100)]
    rows=[]
    for m in LEAD+R:
        for v in (POOL if m in LEAD else ADD):
            row=trial(m,v,'cuda:1',data)
            print(row,flush=True)
            rows.append(row)
            pd.DataFrame(rows).to_csv(RES/'smoke.csv',index=False)
    print('free GiB',shutil.disk_usage(D).free/2**30,'train GPU hours excluding validation/startup',sum(r['ms'] for r in rows)*3*5904/3600000)
if __name__=='__main__':smoke()
