from dynamics import *
from concurrent.futures import ThreadPoolExecutor
import time

def binding(g,rows):
    sources_used=sources()
    keys=[k for k in sources_used if k.startswith('../') or k in ('common15.py','geometry.py','dynamics.py','replay.py','research.yaml','scoped.py')]
    return dict(code={k:sources_used[k] for k in keys},members=rows,mask=g.mask_id,
                data=sha(json.dumps(g.prov,sort_keys=True).encode()),torch=str(torch.__version__),numpy=np.__version__)

class Cache:
    def __init__(self,pop,bound):
        self.root=C/pop;self.token=sha(json.dumps(bound,sort_keys=True).encode())
        self.recovered=[]
    def paths(self,m,s,key):
        name=f'{m}_{s}_{key}'
        return self.root/(name+'.npz'),self.root/(name+'.json')
    def get(self,m,s,key):
        p,meta=self.paths(m,s,key)
        if not p.exists() or not meta.exists():return None
        try:
            x=json.loads(meta.read_text())
            assert x['binding']==self.token and x['file']==p.name and x['sha256']==digest(p)
            with np.load(p,allow_pickle=False) as z:return dict(z)
        except (AssertionError,ValueError,KeyError,OSError):
            self.recovered.append(p.name)
            return None
    def put(self,m,s,key,values):
        assert all(np.isfinite(v).all() for v in values.values())
        p,meta=self.paths(m,s,key)
        atom(p,lambda f:np.savez(f,**values))
        dump(meta,dict(binding=self.token,file=p.name,sha256=digest(p),windows=len(values['arr'])))

def reference(pop,m,s,key):
    root=V/pop
    d=pd.read_parquet(root/'reset.parquet')
    k=100 if key=='A' else 1
    frame=d.query('model==@m and seed==@s and path=="C1_avg" and steps==100 and scope=="full" and end==100 and mode=="state" and k==@k')
    return frame.set_index('flight',verify_integrity=True)[AXES].sort_index()
def endpoints(pop,g,m,s,key,record):
    parts=[]
    for ch in g.channels:
        _,avg=ch.read(record['arr'],record['dep'])
        parts.append(ch.reduce((avg-ch.avg)**2,np.ones(len(avg),bool)))
    frame=pd.DataFrame(np.column_stack(parts),columns=AXES).groupby(g.ids.flight).mean()
    refs=[reference(pop,m,s,key)]
    if key=='A':
        d=pd.read_parquet(V/pop/'auto.parquet')
        refs.append(d.query('model==@m and seed==@s and path=="C1_avg" and steps==100 and scope=="full" and end==100').set_index('flight',verify_integrity=True)[AXES].sort_index())
    for ref in refs:
        assert frame.index.equals(ref.index)
        np.testing.assert_allclose(frame,ref,atol=2e-5,rtol=5e-4)
    return max(float(abs(frame-ref).values.max()) for ref in refs)

def info(g,out):
    atom(out/'clock.npz',lambda f:np.savez_compressed(f,window=g.ids.window.to_numpy(str),stamps=g.stamps))
    g.screen.to_parquet(out/'cycles.parquet',index=False)
    summary=[]
    for j,ch in enumerate(g.channels):
        for k,mask in enumerate(ch.mask):
            counts=np.add.reduceat(mask,ch.off[:-1]);ok=counts>0
            assert np.array_equal(ok,g.selected if k else np.ones(len(ok),bool))
            first=np.minimum.reduceat(np.where(mask,ch.tau,np.inf),ch.off[:-1])
            g.screen[f'points{23+k}_{"vw"[j]}']=counts
            g.screen[f'first{23+k}_{"vw"[j]}']=np.where(ok,first,np.nan)
            summary.append(dict(stage='E'+str(23+k),channel='vw'[j],points=int(mask.sum()),total=len(mask),
                windows=int(ok.sum()),all_windows=len(ok),flights=g.ids[ok].flight.nunique(),all_flights=g.ids.flight.nunique(),
                first_min=first[ok].min(),first_median=np.median(first[ok]),first_max=first[ok].max()))
        early=(np.arange(1,100)*.02<g.period[:,1:100,j])
        short=ch.left<0
        summary.append(dict(stage='E22_prefix',channel='vw'[j],points=int(short.sum()),total=len(short),
                            windows=len(g.ids),all_windows=len(g.ids),flights=g.ids.flight.nunique(),all_flights=g.ids.flight.nunique(),
                            short_nodes=int(early.sum()),nodes=early.size))
    g.screen.to_parquet(out/'cycles.parquet',index=False)
    pd.DataFrame(summary).to_csv(out/'coverage.csv',index=False)

def simulate(pop,only_test=False):
    start=time.monotonic()
    nets,rows=load_models(pop)
    inp=inputs15(pop)
    if only_test:
        inp=list(inp);inp[1]=inp[1].iloc[:16];inp[2]=inp[2][:16];inp[3]=inp[3][:16]
    g=Geometry(inp)
    checks=tests(g,nets)
    if only_test:
        dump(O/'tests.json',checks);print(checks);return
    out=O/pop;out.mkdir(exist_ok=True)
    bound=binding(g,rows);cache=Cache(pop,bound)
    info(g,out);dump(out/'inputs.json',dict(binding=bound,provenance=g.prov))
    print(pop,'clock and isolation checks passed',g.selected.sum(),flush=True)
    idx=np.arange(len(g.ids));valid=idx[g.selected]
    def seedrun(s):
        dec={};baseline={};audit={}
        for m in models:
            for key in 'ADBC':
                x=cache.get(m,s,key)
                if x is None:
                    x=stack([continuous(nets[m,s],g,ix,key) for ix in batch(idx)])
                    cache.put(m,s,key,x)
                if key in 'AD':
                    audit[m+'_'+key]=endpoints(pop,g,m,s,key,x)
                if key=='A':
                    baseline[m]=x
                    dec[m]=decompose(g,x['arr'])
        for m,other in zip(models,models[::-1]):
            net=nets[m,s];A=baseline[m];corr=corrections(dec[m],dec[other])
            for group,ix in [(cfg['E23'],idx),(cfg['E24'],valid)]:
                data={key:cache.get(m,s,key) for key in group}
                missing=[key for key in group if data[key] is None]
                if missing:
                    pieces={key:[] for key in missing}
                    for subset in batch(ix):
                        pre=prefix(net,g,subset)
                        np.testing.assert_allclose(physical(net,pre[0]),A['arr'][subset,50],atol=2e-4,rtol=1e-4)
                        for key in missing:pieces[key].append(branch(net,pre,key,corr[key][subset]))
                    for key in missing:
                        data[key]=stack(pieces[key]);data[key]['correction']=corr[key][ix]
                        cache.put(m,s,key,data[key])
                for key,x in data.items():
                    strict(x['correction'],corr[key][ix])
                    assert len(x['arr'])==len(ix)
                if group==cfg['E23']:
                    for z in 'BCD':
                        b,i,d=[data[key+'_'+z] for key in ('base','input','both')]
                        strict(b['inc'][:,0],A['inc'][:,50])
                        strict(i['inc'][:,0],d['inc'][:,0])
                        strict(i['base'],A['arr'][:,50])
                        strict(b['context'],A['arr'][:,50])
                        strict(i['context'],d['base'])
                        strict(b['base'],d['base'])
                    strict(data['self_plus']['correction'],-data['input_C']['correction'])
                    strict(data['other_minus']['correction'],dec[other]['C'])
            print(pop,m,s,'18 conditions',round(time.monotonic()-start,1),flush=True)
        return audit
    with ThreadPoolExecutor(3) as pool:errors=list(pool.map(seedrun,SEEDS))
    records=[]
    for m in models:
        for s in SEEDS:
            for key in conditions:
                p,meta=cache.paths(m,s,key)
                records.append(dict(model=m,seed=s,condition=key,**json.loads(meta.read_text())))
    pd.DataFrame(records).to_csv(out/'cache.csv',index=False)
    dump(out/'execution.json',dict(tests=checks,endpoint_errors=errors,recovered=cache.recovered,seconds=time.monotonic()-start))
if __name__=='__main__':simulate(sys.argv[1],len(sys.argv)>2)
