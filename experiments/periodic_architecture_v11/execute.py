import multiprocessing as mp
import time
from inputs import *

# The forked workers share immutable tapes. No optimizer or writable historical paths.
CONTEXT=None


def collapse(ids,x):
    return pd.DataFrame(x,columns=AXES).groupby(ids.flight).mean()


def worker(ident):
    pop,folder,ids,models,data,signature,smoke,low,high=CONTEXT
    row,path=models[ident]
    dest=folder/(ident+'.npz')
    record=folder/(ident+'.json')
    if record.exists() and dest.exists():
        rec=json.loads(record.read_text())
        if rec['signature']==signature and digest(dest)==rec['sha256']:
            print('verified resume',ident,flush=True)
            return rec
    start=time.monotonic()
    torch.cuda.set_device(int(row.device))
    device=torch.device('cuda',int(row.device))
    assert str(torch.cuda.get_device_properties(device).uuid)==row.uuid
    net=diag.model_for(row,device)
    archive=np.load(path,mmap_mode='r')
    chunks=[]
    checks={}
    for i in range(0,len(ids),CFG['batch']):
        sl=slice(i,min(i+CFG['batch'],len(ids)))
        chunks.append(batch(net,data,sl,archive[sl],checks,low,high))
    results={k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
    assert all(np.isfinite(y).all() for y in results.values())
    if not smoke:
        old=pd.read_parquet(V8/'native'/pop/(ident+'.parquet')).query("readout=='native' and end==100")
        for mode,k in [('local','L'),('autonomous','A')]:
            ref=old[old['mode']==mode].set_index('flight')[AXES].sort_index()
            obs=collapse(ids,results[k])
            assert obs.index.equals(ref.index)
            check_max(checks,'V8_'+k,obs.values-ref.values)
            np.testing.assert_allclose(obs,ref,atol=TOL['native'][0],rtol=TOL['native'][1])
    for key in ['node_identity','increments','cumulative','projected_feedback','native_identity','signed_identity']:
        assert checks[key]<=TOL['identity'],checks
    np.savez(dest,**results)
    rec=dict(member=ident,signature=signature,checks=checks,path=str(dest.relative_to(HERE)),
             sha256=digest(dest),seconds=round(time.monotonic()-start,3),windows=len(ids))
    dump(record,rec)
    print(ident,rec['seconds'],checks,flush=True)
    return rec


def device_group(group):
    return [worker(k) for k in group]


def freeze():
    paths=[HERE/name for name in ['PLAN.md','research.yaml','core.py','archive.py','inputs.py',
                                    'infer.py','execute.py','analysis_xi.py','run.py']]
    paths.extend(HERE.parent/f'periodic_architecture_v{v}'/name for v,name in [
        (1,'model.py'),(2,'learner.py'),(2,'score.py'),(8,'archives.py'),(8,'diagnostics.py'),
        (9,'e7/analyze.py')])
    paths.append(HERE.parent/'controlled_slow_fast_v1/backbones.py')
    return {os.path.relpath(p,HERE):digest(p) for p in paths}


def run(pop,smoke):
    global CONTEXT
    torch.set_num_threads(1)
    code=freeze()
    if smoke:
        assert pop=='development'
    if not smoke:
        pilot=json.loads((RES/'smoke'/'run.json').read_text())
        assert pilot['code']==code and len(pilot['members'])==5
    if pop=='historical_holdout':
        prev=json.loads((RES/'development'/'run.json').read_text())
        assert prev['code']==code and len(prev['members'])==15
    native,ids,models,prov,data=tapes(pop,smoke)
    name='smoke' if smoke else pop
    out=RES/name
    out.mkdir(exist_ok=True,parents=True)
    prov.update(code=code,torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,stage=name)
    sig=hashlib.sha256(json.dumps(prov,sort_keys=True).encode()).hexdigest()
    folder=CACHE/name/sig
    folder.mkdir(exist_ok=True,parents=True)
    if smoke:
        models={k:v for k,v in models.items() if v[0].seed==17}
    dump(out/'inputs.json',prov)
    ids.to_parquet(out/'windows.parquet',index=False)
    low,high=[np.concatenate([fn([fn(r[3],axis=0) for r in rows],axis=0) for rows in data[-1]])
              for fn in (np.min,np.max)]
    CONTEXT=pop,folder,ids,models,data,sig,smoke,low,high
    print('verified',name,len(ids),len(models),sig,flush=True)
    order=sorted(models,key=lambda k:('transformer' not in k,'tcn' not in k))
    groups=[[k for k in order if models[k][0].device==i] for i in (0,1)]
    with mp.get_context('fork').Pool(2) as pool:
        results=sum(pool.map(device_group,groups),[])
    assert set(r['member'] for r in results)==set(models)
    record=dict(code=code,signature=sig,members=sorted(results,key=lambda x:x['member']),
                observed_min=low.tolist(),observed_max=high.tolist())
    if not smoke:
        from analysis_xi import summarize
        record['analysis']=summarize(pop,native,ids,data,folder,models)
    assert freeze()==code
    dump(out/'run.json',record)
