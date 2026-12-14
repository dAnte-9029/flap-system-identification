import pytest
from models13 import *

def make(m,v):
    torch.manual_seed(17)
    return construct(m,v,17,torch.zeros(16),torch.ones(16)).double()

@pytest.mark.parametrize('m',LEAD+R)
def test_rollout(m):
    ref=make(m,'Full' if m in LEAD else 'RU')
    old=model_data.ExplicitPredictor(m,ref.mean,ref.scale).double()
    old.load_state_dict(ref.state_dict())
    h,u=torch.randn(3,21,16,dtype=torch.double),torch.randn(3,100,4,dtype=torch.double)
    def run(net,cmd=u):return net(h,cmd,h[:,-1,:6])
    a,b=run(old),run(ref)
    assert torch.equal(a,b)
    for y in (a,b):y.sum().backward()
    for p,q in zip(old.parameters(),ref.parameters()):assert torch.equal(p.grad,q.grad)
    for v in POOL if m in LEAD else ADD:
        net=make(m,v)
        net.trace=[]
        z=run(net)
        if m in LEAD:
            t=pd.DataFrame(net.trace)
            for j,g in t.groupby('layer'):
                if m=='tcn':
                    d=2**j
                    assert ((g.H==2).sum(),(g.H==1).sum(),(g.R==2).sum())==(d,d,100-2*d)
                    assert (g['first']==g.k-2*d).all() and (g['last']==g.k-d).all()
                else:
                    assert ((g.H>=2).sum(),(g.R>=2).sum())==(30,98)
                    assert (g.before==np.minimum(31,21+g.k)).all() and (g.after==np.minimum(31,22+g.k)).all()
                assert (g.active==(g.ms>0)).all()
            if v=='PoolR':assert torch.equal(z[:,:3],a[:,:3])
            else:assert not torch.equal(z[:,1],a[:,1])
            net.trace=None
            z.sum().backward()
            assert net.encoder.history_input.weight.grad.norm()>0
        else:
            assert torch.equal(a,z)
            z.sum().backward()
            assert net.branch.out.weight.grad.norm()>0 and net.branch.ab.weight.grad.norm()==0
            torch.optim.SGD(net.parameters(),lr=.001).step()
            net.zero_grad()
            run(net).sum().backward()
            assert net.branch.ab.weight.grad.norm()>0
        with torch.no_grad():
            y=run(net)
            cmd=u.clone()
            cmd[:,32:]+=2
            assert torch.equal(y[:,:33],run(net,cmd)[:,:33])
            run(net,-u)
            assert torch.equal(y,run(net))
            torch.testing.assert_close(y[1:],net(h[1:],u[1:],h[1:,-1,:6]))

def test_views():
    layer=make('transformer','Full').encoder.layers[0]
    x=torch.randn(2,1,48,dtype=torch.double)
    cache=tuple(torch.randn(2,3,31,16,dtype=torch.double,requires_grad=True) for _ in range(2))
    orig=[a.clone() for a in cache]
    y,c=attend(layer,x,cache,14,'PoolBoth')
    _,ref=layer(x,cache)
    for i in range(2):
        assert torch.equal(c[i],ref[i]) and torch.equal(cache[i],orig[i])
    q,k,v=[t.view(2,1,3,16).transpose(1,2) for t in layer.qkv(layer.norm1(x)).chunk(3,-1)]
    w=(q@torch.cat([cache[0],k],2).transpose(-1,-2)/4).softmax(-1)
    z=w[...,-1:]*v
    for s in [slice(0,17),slice(17,31)]:
        z=z+w[...,s].sum(-1,keepdim=True)*cache[1][:,:,s].mean(2,keepdim=True)
    z=x+layer.output(z.reshape(2,1,48))
    torch.testing.assert_close(y,z+layer.ff(layer.norm2(z)),atol=1e-12,rtol=0)
    y.sum().backward()
    assert cache[1].grad.norm()>0
    const=torch.ones_like(cache[1])
    for k in [0,1,2,29,30,31,99]:
        assert torch.equal(pool(const,k,'PoolBoth'),const)
    l=make('tcn','Full').encoder.layers[2]
    cache=[torch.randn(3,51,dtype=torch.double) for _ in range(8)]
    cache[4]=cache[0]
    x=cache[1]
    a,new=taps(l,x,cache,0,'PoolBoth')
    assert torch.equal(a,l.step(x,cache)[0]) and new[-1] is x and new[3] is cache[0]

def test_lags():
    x=torch.zeros(1,10)
    for k in [0,1,4,8,16]:
        past=[torch.full_like(x,i+1,requires_grad=True) for i in range(k)]
        a=records(x,past,'Separate')
        if not k:
            assert a is None
            continue
        assert a[0,:,0].tolist()==[k+1-i for i in (1,4,8,16) if i<=k]
        assert torch.equal(records(x,past,'Mean'),a.mean(1,True).expand_as(a))
        assert not records(x,past,'Current').any()
    b=Branch(54,17)
    nn.init.normal_(b.out.weight)
    h=torch.randn(1,54)
    y=b(h,x,past,'Separate')
    y.sum().backward()
    assert all(past[-i].grad.norm()>0 for i in LAGS)
    past[-1],past[-4]=past[-4],past[-1]
    assert not torch.allclose(y,b(h,x,past,'Separate'))
    assert torch.equal(b(h,x,[x]*16,'Mean'),b(h,x,[x]*16,'Separate'))

def test_keys_stats():
    for seq in [[1,1],[1,3]]:
        with pytest.raises(AssertionError):aligned(pd.DataFrame({'k':seq}),['k'],[(1,),(2,)])
    w,fl,_=paired.weights(DEV)
    a=np.arange(27.)
    strict(w[-10000:]@a,a[np.random.default_rng(17).integers(27,size=(10000,27))].mean(1))
    assert fl==sorted(fl)
    coefficients.polar(np.array([1+2j]),np.array([0j]))
    assert json.loads((RES/'data.json').read_text())==json.loads((old(12)/'results/data.json').read_text())
    assert json.loads((RES/DEV/'native.json').read_text())['closure']<1e-10
