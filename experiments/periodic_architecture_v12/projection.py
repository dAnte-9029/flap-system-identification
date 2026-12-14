"""Native-clock reconstruction. QR projectors are independent of E7's least-squares fits."""
from setup12 import *
from collections import defaultdict


def basis(phi,k):
    a=phi[:,None]*np.arange(1,k+1)
    return np.stack([np.cos(a),np.sin(a)],-1).reshape(len(phi),2*k)


def project(X,Y):
    q,r=np.linalg.qr(X)
    v=q.T@Y
    return q@v,np.linalg.solve(r,v)


def split(phi,accepted,slow,raw):
    use=np.concatenate([ix for _,ix,_ in accepted])
    fluc=raw-slow
    y=fluc[use].reshape(len(use),-1)
    X=basis(phi[use],3)
    fixed,_=project(X,y)
    per=[];high=[];coef=[]
    for cycle,ix,k in accepted:
        a=basis(phi[ix],k)
        b=fluc[ix].reshape(len(ix),-1)
        local,c=project(a[:,:6],b)
        # Preserve E7 serialization where a QR solution rounds to the adjacent float32.
        saved=np.linalg.lstsq(a[:,:6],b,rcond=None)[0]
        strict(c,saved)
        c=saved
        per.append(local)
        high.append(local if k==3 else project(a,b)[0])
        coef.append(c.reshape(3,2,-1,3))
    per=np.concatenate(per)
    high=np.concatenate(high)
    w=raw[use]
    comp=[slow[use]]+[z.reshape(w.shape) for z in (fixed,per-fixed,high-per,y-high)]
    energy=np.stack([(v[:,0]**2).mean(0) for v in comp],-1)
    orth=strict(energy[:,1:].sum(-1),(y[:,:3]**2).mean(0))
    e=w[:,1:]-w[:,:1]
    err=[x[:,1:]-x[:,:1] for x in comp]
    sq=[x*x for x in err]+[2*x*z for x,z in itertools.combinations(err,2)]
    scores=np.stack([np.mean(x,0) for x in [e*e,*sq]],-1)
    closure=strict(scores[:,:,0],scores[:,:,1:].sum(-1))
    centered=w[:,0]-w[:,0].mean(0)
    pred,_=project(np.column_stack((np.ones(len(X)),X)),centered)
    assoc=1-((centered-pred)**2).sum(0)/(centered**2).sum(0)
    s=comp[0][:,0]; f=y[:,:3]
    cov=((s-s.mean(0))*(f-f.mean(0))).mean(0)
    strict(centered.var(0),s.var(0)+f.var(0)+2*cov)
    observed=np.column_stack((energy,s.std(0),f.std(0),cov,assoc))
    return observed,scores,np.stack(coef),orth,closure


def score(pop,native,ids,paths,label):
    from score import trajectory,filtered_prediction
    screen=pd.read_parquet(anchored(pop)/'screen.parquet').query('max_order>=3 and window_has_two_order3')
    groups=defaultdict(list)
    for b in screen.itertuples():
        groups[b.flight,b.trace,b.window,b.channel].append((b.cycle,b.samples,b.max_order))
    assert len(groups)==2*len(ids)
    n=len(ids)
    values=np.empty((n,6,9))
    scores=np.empty((n,6,paths.shape[2],17))
    co=[];keys=[]; orth=closure=0.
    counts=np.zeros((2,3),int)
    for trace,block in ids.groupby('trace'):
        with np.load(native/(trace+'.npz')) as z:data=dict(z)
        for r in block.itertuples():
            t0=r.decision_us*1e-6
            for j,ch in enumerate('vw'):
                t=data['t'+ch];lo,hi=t.searchsorted([t0,t0+2],'right')
                phi=data['phi'+ch][lo:hi]
                assert np.all(np.diff(phi)>0) and data['good'+ch][lo:hi].all()
                accepted=[]
                for cycle,num,k in groups.pop((r.flight,trace,r.window,ch)):
                    ix=np.flatnonzero((phi>=cycle*2*np.pi)&(phi<(cycle+1)*2*np.pi))
                    assert len(ix)==num and phi[0]<=cycle*2*np.pi and phi[-1]>=(cycle+1)*2*np.pi
                    accepted.append((cycle,ix,k))
                    keys.append((r.flight,trace,r.window,ch,cycle))
                    counts[j,2]+=num
                assert len(accepted)>=2 and np.all(np.diff([x[0] for x in accepted])>0)
                counts[j,:2]+=[hi-lo,len(accepted)]
                x=data['raw'+ch]
                p=trajectory(paths,r.Index,j,((t[lo:hi]-t0)*50).clip(0,100))
                sm,avg=filtered_prediction(t,x,data['left'+ch][lo:hi],lo,hi,p,t0,data['pub'+ch],np.ones(len(phi),bool))
                assert np.allclose(avg,data['avg'+ch][lo:hi],atol=2e-6)
                a,b,c,o,d=split(phi,accepted,np.concatenate([avg[:,None],sm],1),np.concatenate([x[lo:hi,None],p],1))
                sl=slice(j*3,j*3+3)
                values[r.Index,sl]=a
                scores[r.Index,sl,:,0]=np.mean((p-x[lo:hi,None])**2,0).T
                scores[r.Index,sl,:,1:]=b.transpose(1,0,2)
                co.append(c.astype('f'))
                orth=max(orth,o);closure=max(closure,d)
    assert not groups and np.isfinite(scores).all()
    base=LOCAL/pop
    base.mkdir(exist_ok=True,parents=True)
    df=pd.DataFrame(keys,columns=['flight','trace','window','channel','cycle'])
    assert not df.duplicated().any()
    df.to_parquet(base/(label+'_keys.parquet'),index=False)
    np.save(base/(label+'_coeff.npy'),np.concatenate(co))
    np.save(base/(label+'_scores.npy'),scores)
    ix=pd.MultiIndex.from_tuples([(r.flight,r.window,a) for r in ids.itertuples() for a in AXES],names=KEY)
    truth=pd.DataFrame(values.reshape(-1,9),index=ix,columns=TERMS+['sd_slow','sd_within','cov','raw_r2'])
    return truth,scores,dict(orthogonal=orth,closure=closure,full_beats_samples_vw=counts.tolist())


def native_check(pop):
    native,ids,models,prov=checked(pop)
    out=RES/pop
    out.mkdir(parents=True,exist_ok=True)
    ids.to_parquet(out/'windows.parquet',index=False)
    dump(out/'inputs.json',prov)
    print(pop,'verified XI files',len(prov['files']),flush=True)
    paths=np.stack([np.load(p) for _,p in models.values()],axis=2)
    obs,scores,checks=score(pop,native,ids,paths,'old')
    d=anchored(pop)
    t=pd.read_parquet(d/'truth.parquet').query("variant=='primary'")
    win=pd.read_parquet(V9/'e6'/f'{pop}_windows.parquet')
    b=pd.read_parquet(d/'windows_primary.parquet')
    e6=aligned(win,KEY,obs.index)
    e7=aligned(t,KEY,obs.index)
    checks['energy']=strict(obs[TERMS],e7[TERMS])
    checks['full']=strict(scores[:,:,:,0].reshape(-1,15),e6[list(models)])
    keys=[(*key,r.model,r.seed) for key in obs.index for r,_ in models.values()]
    b=aligned(b,MKEY,keys)
    checks['E7']=strict(scores[:,:,:,1:].reshape(-1,16),b[METRICS])
    obs.to_parquet(LOCAL/pop/'truth.parquet')
    checks['members']=list(models)
    dump(out/'native.json',checks)
    print(checks)
