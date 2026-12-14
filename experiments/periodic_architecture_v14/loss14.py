from base14 import *

def kernel(t,x,left,lo,hi,pub,dec):
    start=t.searchsorted(left.min(),'right')-1
    assert start>=0 and (pub[start:lo]<=dec+1e-12).all()
    a=t[start:hi-1];b=t[start+1:hi]
    # Integrate linear basis functions on the intersection with the beat.
    length=(np.minimum(b,t[lo:hi,None])-np.maximum(a,left[:,None])).clip(0)
    w=length/(t[lo:hi]-left)[:,None]
    first=w*length/(2*(b-a))
    mat=np.pad(first,((0,0),(0,1)))+np.pad(w-first,((0,0),(1,0)))
    assert abs(mat.sum(1)-1).max()<1e-10
    return mat[:,lo-start:],mat[:,:lo-start]@x[start:lo]

def prepare(part):
    ids=pd.read_parquet(study.CACHE/part/'windows.parquet')
    raw=model_data.inputs(part,'C1',100)
    avg=model_data.inputs(part,'C2',100)
    checks={}
    for j,ch in enumerate('vw'):
        t,m,y=raw[3+j*3:6+j*3];target=avg[5+j*3]
        n,l=t.shape
        W=np.lib.format.open_memmap(C/f'{part}{ch}.npy','w+',dtype='f',shape=(n,l,l))
        P=np.zeros_like(y)
        mx=0.
        for trace,g in ids.groupby('trace'):
            with np.load(study.CACHE/part/(trace+'.npz')) as z:d=dict(z)
            clock=d['t'+ch];x=d['raw'+ch];pub=d['pub'+ch]
            for r in g.itertuples():
                i=r.Index;dec=r.decision_us*1e-6
                a,b=clock.searchsorted([dec,dec+2],'right');k=b-a
                assert k==m[i].sum() and np.array_equal(t[i,:k],(clock[a:b]-dec).astype('f'))
                assert np.array_equal(y[i,:k],x[a:b].astype('f'))
                left=d['left'+ch][a:b]
                w,p=kernel(clock,x,left,a,b,pub,dec)
                W[i,:k,:k]=w;P[i,:k]=p
                mx=max(mx,float(abs(w@x[a:b]+p-target[i,:k]).max()))
                if i<32:
                    q=x[a:b]*.93+.2
                    ref,truth=score.filtered_prediction(clock,x,left,a,b,q[:,None],dec,pub,np.ones(k,bool))
                    strict(w@q+p,ref[:,0]);strict(w@x[a:b]+p,truth)
        W.flush();np.save(C/f'{part}{ch}pre',P)
        assert mx<2e-5
        checks[ch]=mx
        print(part,ch,mx)
    dump(O/(part+'_kernel.json'),checks)

def data(part):
    a=model_data.inputs(part,'C1',100)
    b=model_data.inputs(part,'C2',100)
    for j,ch in enumerate('vw'):
        a.extend([b[5+j*3],np.load(C/f'{part}{ch}.npy',mmap_mode='r'),np.load(C/f'{part}{ch}pre.npy')])
    return a

def terms(net,b):
    h,x,u=b[:3]
    path=net(h,u,x)
    raw=avg=0
    for j in range(2):
        t,m,y=b[3+j*3:6+j*3];target,w,p=b[9+j*3:12+j*3]
        sl=slice(j*3,j*3+3)
        pos=(t*50).clamp(0,100)
        left=pos.long().clamp_max(99)
        idx=left[:,:,None].expand(-1,-1,3)
        z=path[:,:,sl]
        q=torch.lerp(z.gather(1,idx),z.gather(1,idx+1),(pos-left)[:,:,None])
        def mse(e):
            return (((e/net.scale[sl]).square().mean(-1)*m).sum(1)/m.sum(1))
        raw=raw+mse(q-y)
        # Independent sums avoid reduced-precision matrix multiplication.
        out=torch.stack([(w*q[:,None,:,a]).sum(-1) for a in range(3)],-1)+p
        avg=avg+mse(out-target)
    return raw*.5,avg*.5

def tests():
    t=np.array([0,.02,.041,.06,.079,.104,.12,.139])
    x=np.arange(24).reshape(8,3)**1.2
    left=np.array([0,.01,.041,.06,.065])
    w,p=kernel(t,x,left,3,8,t,.05)
    ref,_=score.filtered_prediction(t,x,left,3,8,x[3:,None]*2,.05,t,np.ones(5,bool))
    err=strict(w@(x[3:]*2)+p,ref[:,0])
    torch.manual_seed(17);torch.set_num_threads(1)
    b=[torch.tensor(v[:8]).double() if v.dtype!=bool else torch.tensor(v[:8]) for v in data('train')]
    net=model_data.ExplicitPredictor('tcn',*map(torch.tensor,model_data.stats('C1'))).double()
    pars=list(net.parameters())
    def grad(v):return torch.cat([a.flatten() for a in torch.autograd.grad(v.mean(),pars,retain_graph=True)])
    r,a=terms(net,b)
    ref=model_data.native_loss(net,b[:9])
    strict(r.detach(),ref.detach());strict(grad(r+0*a),grad(ref))
    g=grad(a);assert g.norm()>0
    d=torch.randn_like(g);d/=d.norm()
    with torch.no_grad():
        orig=net(b[0],b[2],b[1])
        vec=torch.nn.utils.parameters_to_vector(pars)
        def f(e):
            torch.nn.utils.vector_to_parameters(vec+d*e,pars)
            return terms(net,b)[1].mean().item()
        fd=(f(1e-6)-f(-1e-6))/2e-6
        np.testing.assert_allclose(fd,(g@d).item(),atol=1e-6,rtol=1e-5)
        f(0)
        for i in [5,8,9,10,12,13]:b[i].zero_()
        assert torch.equal(net(b[0],b[2],b[1]),orig)
    dump(O/'loss_test.json',dict(synthetic=err,directional=fd,analytic=(g@d).item(),avg_norm=g.norm().item()))
if __name__=='__main__':
    for part in ['train','validation']:prepare(part)
    tests()
