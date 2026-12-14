import pytest
from variants import *
from projection import split
from coefficients import polar
from paired import weights,linear,residual_corr


@pytest.mark.parametrize('bad',[[('a',1),('a',1)],[('a',1),('b',2)]])
def test_keys(bad):
    with pytest.raises(AssertionError):
        aligned(pd.DataFrame(bad,columns=['f','s']),['f','s'],[('a',1),('a',2)])


@pytest.mark.parametrize('name',R)
@pytest.mark.parametrize('enc',['R','F'])
def test_memory(name,enc):
    mean,scale=map(torch.tensor,model_data.stats('C1'))
    torch.manual_seed(17)
    full=construct(name,enc+'U',17,mean,scale)
    torch.manual_seed(17)
    fixed=construct(name,enc+'C',17,mean,scale)
    assert state_hash(full)==state_hash(fixed)
    a,x,u,*_=model_data.inputs('train','C1',100)
    h=torch.tensor(a[:8],requires_grad=True)
    h0=h.clone()
    x=torch.tensor(x[:8]);u=torch.tensor(u[:8,:5])
    trace=[]
    def hook(cell,args):
        state,m=args
        both=m if isinstance(m,tuple) else (m,)
        for value in both:value.retain_grad()
        trace.append((state,both))
    fixed.encoder.cell.register_forward_pre_hook(hook)
    y=fixed(h,u,x)
    other=full(h,u,x)
    assert torch.equal(y[:,:2],other[:,:2]) and not torch.equal(y[:,2:],other[:,2:])
    assert len(trace)==5 and len(trace[0][1])==(2 if name=='lstm' else 1)
    for i,(state,mem) in enumerate(trace):
        assert all(a is b for a,b in zip(mem,trace[0][1]))
        torch.testing.assert_close(state[:,:6]*scale[:6]+mean[:6],y[:,i])
        if i:assert not torch.equal(state[:,:6],trace[0][0][:,:6])
    y[:,-1].sum().backward()
    assert all(x.grad.abs().sum()>0 for x in trace[0][1])
    assert torch.equal(h,h0) and (h.grad.abs().sum((0,2))>0).all()
    if enc=='R':
        torch.manual_seed(17)
        original=model_data.ExplicitPredictor(name,mean,scale)
        assert state_hash(original)==state_hash(full) and torch.equal(original(h,u,x),other)


def test_support_and_closure():
    rng=np.random.default_rng(17)
    x=rng.normal(size=(40,4,3));s=x*.12
    phi=np.arange(40)*2*np.pi/12
    accepted=[(1,np.arange(12,24),3),(2,np.arange(24,36),4)]
    a,b,*_=split(phi,accepted,s,x)
    strict(b[:,:,0],b[:,:,1:].sum(2))
    x[0]+=100
    c,d,*_=split(phi,accepted,s,x)
    strict(a,c);strict(b,d)


def test_phase():
    a=np.array([np.exp(1j*np.deg2rad(179)),0,1e-16])
    b=np.array([np.conj(a[0]),2,-1])
    deg,r,p,_=polar(a,b)
    strict(deg[0],2);strict(p[1],0);strict(r+p,abs(a-b)**2)


def test_draws():
    w,fl,_=weights(DEV)
    x=np.arange(27*3).reshape(27,3)
    tab=linear(DEV,[({},x)])
    ix=np.random.default_rng(17).integers(27,size=(10000,27))
    strict(w[-10000:]@x.mean(1),x[ix].mean((1,2)))
    strict(tab.lo,np.quantile(x[ix].mean((1,2)),.025))
    g=np.array([np.eye(3)+np.ones((3,3))*i for i in range(27)])
    z=residual_corr(w[:1],g,1)
    a=np.linalg.inv(g.mean(0))
    strict(z,-a[1,2]/np.sqrt(a[1,1]*a[2,2]))


def test_baseline():
    b=pd.read_csv(RES/'baseline.csv')
    x=pd.read_csv(RES/'initial.csv')
    assert len(b)==9 and b.forecast_max.max()==0
    assert len(x)==24 and (x.groupby('reference').order.nunique()==1).all()
    assert x.groupby('reference').initial.nunique().eq(2).all()
    for s in SEEDS:
        ref=x[x.id.str.endswith(str(s))]
        assert ref.order.nunique()==1


def test_contrasts():
    from e14 import effects
    t=effects(9.,2.,5.,1.,7.)
    assert t['interaction']==3.
    assert t['MLP-RU']==t['mean_encoding']+t['mean_memory']+t['MLP-FC']
    assert t['RC-RU']<0<t['FC-FU']


def test_family():
    from paired import describe
    g=np.random.default_rng(17).normal(size=(27,4,3))
    x=describe(DEV,weights(DEV)[0]@g.mean(2),family='check')
    ix=np.random.default_rng(17).integers(27,size=(10000,27))
    b=g[ix].mean((1,3))
    z=(b-g.mean((0,2)))/b.std(0,ddof=1)
    strict(x.critical,np.quantile(abs(z).max(1),.95))


def test_kept_trajectories():
    for complete in (LOCAL/'members').glob('*/complete.json'):
        receipt=json.loads(complete.read_text())
        assert receipt['updates']==5904
        uid=receipt['id']
        assert receipt['order']==pd.read_csv(RES/'initial.csv').set_index('id').loc[uid,'order']
        record=RES/(uid+'_resume.json')
        if record.exists():
            meta=json.loads(record.read_text())
            assert receipt['best_epoch']>meta['prior_best_epoch']
            assert meta['replay_delta']<=TOL['native'][0]+TOL['native'][1]*meta['prior_best_score']
