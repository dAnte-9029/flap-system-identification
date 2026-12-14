from geometry import *
from copy import deepcopy

def tensors(x):
    if torch.is_tensor(x):yield x
    elif isinstance(x,(list,tuple)):
        for v in x:yield from tensors(v)
    else:assert isinstance(x,int)
def private(mem):
    clone=deepcopy(mem)
    assert not {x.untyped_storage().data_ptr() for x in tensors(mem)} & {x.untyped_storage().data_ptr() for x in tensors(clone)}
    return clone
def setup(net,g,ix):
    mean=net.mean;sd=net.scale
    h=(torch.from_numpy(g.raw[ix])-mean)/sd
    u=(torch.from_numpy(g.u[ix])-mean[6:10])/sd[6:10]
    return h[:,-1,:6],net.encoder.initialize(h,100),u
def step(net,state,memory,command):
    z,next_mem=net.encoder.step(torch.cat([state,command],1),memory)
    return .1*net.increment(z),next_mem
def physical(net,x):return (x*net.scale[:6]+net.mean[:6]).numpy()
def slow(g,ix,k,errors):
    return np.einsum('bct,btcd->bcd',g.Q[ix,:,k,:k+1],errors[:,:k+1].reshape(len(ix),k+1,2,3)).reshape(-1,6)

@torch.inference_mode()
def continuous(net,g,ix,condition):
    state,mem,u=setup(net,g,ix)
    arr=np.empty((len(ix),101,6),'f');dep=np.empty_like(arr)
    inc=np.empty_like(arr[:,:100]);corr=np.zeros(arr.shape);err=np.zeros_like(corr)
    arr[:,0]=dep[:,0]=g.raw[ix,-1,:6]
    for k in range(100):
        if k and condition!='A':
            err[:,k]=arr[:,k].astype(float)-g.truth[ix,k]
            s=slow(g,ix,k,err)
            corr[:,k]={'B':s,'C':err[:,k]-s,'D':err[:,k]}[condition]
            dep[:,k]=arr[:,k]-corr[:,k]
            if condition=='D':
                np.testing.assert_array_equal(dep[:,k],g.truth[ix,k])
                state=(torch.from_numpy(dep[:,k])-net.mean[:6])/net.scale[:6]
            else:state=state-(torch.from_numpy(corr[:,k])/net.scale[:6]).float()
        delta,mem=step(net,state,mem,u[:,k])
        inc[:,k]=(delta*net.scale[:6]).numpy()
        state=state+delta
        arr[:,k+1]=dep[:,k+1]=physical(net,state)
    return dict(arr=arr,dep=dep,corr=corr,inc=inc)

def decompose(g,arr):
    err=arr[:,:51].astype(float)-g.truth[:,:51]
    err[:,0]=0.
    e=err[:,50];s=slow(g,np.arange(len(arr)),50,err);f=e-s
    h,ref=[np.column_stack(z) for z in zip(*(ch.project(arr) for ch in g.channels))]
    strict(e,s+f);strict(h+(f-h),f)
    return dict(B=s,C=f,D=e,H=h,N=f-h,reference=ref)

def corrections(decomp,peer):
    return {**{'input_'+k:decomp[k] for k in 'BCD'},
            **{'base_'+k:decomp[k] for k in 'BCD'},
            **{'both_'+k:decomp[k] for k in 'BCD'},
            'self_plus':-decomp['C'],'other_plus':-peer['C'],'other_minus':peer['C'],
            'input_H':decomp['H'],'input_N':decomp['N']}

@torch.inference_mode()
def prefix(net,g,ix):
    x,mem,u=setup(net,g,ix)
    for k in range(50):
        inc,mem=step(net,x,mem,u[:,k])
        x=x+inc
    return x,mem,u[:,50:]

@torch.inference_mode()
def branch(net,pre,key,c):
    x,mem,u=pre
    state=x.clone();mem=private(mem)
    c=(torch.from_numpy(c)/net.scale[:6]).float()
    both=key.startswith('both')
    context=state if key.startswith('base') else state-c
    base=state-c if both or key.startswith('base') else state
    inc=[];arr=[]
    for j,cmd in enumerate(u.unbind(1)):
        delta,mem=step(net,context if j==0 else state,mem,cmd)
        state=(base if j==0 else state)+delta
        inc.append(delta*net.scale[:6]);arr.append(physical(net,state))
    return dict(arr=np.stack(arr,1),inc=torch.stack(inc,1).numpy(),base=physical(net,base),context=physical(net,context))

def batch(ix):
    for i in range(0,len(ix),cfg['batch']):yield ix[i:i+cfg['batch']]
def stack(pieces):return {key:np.concatenate([p[key] for p in pieces]) for key in pieces[0]}

def tests(g,nets):
    t=np.arange(101)*.02
    for T in [.2,.273]:
        w=quadrature(t,t,np.full(len(t),T))
        strict(w.sum(1),np.minimum(t/T,1))
        strict(w@t,(t*t-np.maximum(0,t-T)**2)/(2*T))
    strict(quadrature(t,t,np.full(len(t),.2))[10:]@np.sin(2*np.pi*t/.2),0)
    a=np.linspace(0,4*np.pi,39,endpoint=False)
    coef=np.arange(6)/7
    strict(np.linalg.pinv(design(a,3))@(design(a,3)@coef),coef)
    assert not choose([{1,2},{2,3}]) and choose([{1,2,3},{1,2,3}])==[2,3]
    results={}
    ix=np.flatnonzero(g.selected)[:8]
    for m in models:
        net=nets[m,17]
        A=continuous(net,g,ix,'A')
        pre=prefix(net,g,ix)
        unchanged=[x.clone() for x in tensors(pre)]
        c=A['arr'][:,50].astype(float)-g.truth[ix,50]
        def run(keys):return {k:branch(net,pre,k,c if k!='A' else c*0) for k in keys}
        keys=['A','input_D','base_D','both_D']
        x=run(keys);y=run(keys[::-1])
        for k in keys:
            for col in x[k]:strict(x[k][col],y[k][col])
        for a,b in zip(unchanged,tensors(pre)):assert torch.equal(a,b)
        strict(x['A']['arr'],A['arr'][:,51:])
        strict(x['base_D']['inc'][:,0],A['inc'][:,50])
        strict(x['input_D']['inc'][:,0],x['both_D']['inc'][:,0])
        strict(x['input_D']['base'],x['A']['base'])
        strict(x['base_D']['context'],x['A']['context'])
        # Alter every unavailable label; the intervention function receives only the prefix.
        early=A['arr'].astype(float)-g.truth[ix];early[:,0]=0
        f=early[:,50]-slow(g,ix,50,early)
        early[:,51:]+=999
        f2=early[:,50]-slow(g,ix,50,early)
        strict(f,f2)
        strict(branch(net,pre,'input_C',f)['arr'],branch(net,pre,'input_C',f2)['arr'])
        results[m]=dict(cache_storage_disjoint=True,permutation_exact=True,zero_exact=True,
                        first_increment_exact=True,late_labels_invariant=True)
    return results
