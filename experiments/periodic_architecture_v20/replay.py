from run import *
sys.path.insert(0, str(HERE.parent/'periodic_architecture_v12'))
import projection
from variants import forecast
from evaluate12 import validate
import archives
from study import rate

projection.LOCAL = LOCAL
DEV = 'development'
AXES = projection.AXES
KEY = ['flight','network','variant','seed','axis']


@torch.inference_mode()
def replay(j, val, flights, h, u):
    m,v,s = j
    path = source(*j)
    cfg = json.loads((path.parent/'config.json').read_text())
    curve = pd.read_csv(path.parent/'curve.csv')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    assert (ck['model'],ck['arm'],ck['seed'])==(m,'C1',s)
    assert cfg['batch']==256 and cfg['rollout_steps']==100
    assert np.array_equal(curve.updates,41*np.arange(1,145))
    np.testing.assert_allclose(curve.lr,[rate(i) for i in range(1,145)])
    assert ck['epoch']==curve.validation.argmin()+1 and (curve.parameter_delta>0).all()
    np.testing.assert_allclose(ck['score'],curve.validation.min())
    net = build(m,v,*map(torch.tensor,model_data.stats('C1')))
    for k in ('mean','scale'):
        assert torch.equal(getattr(net,k),ck['state'][k])
    net.load_state_dict(ck['state'])
    net.cuda().eval()
    torch.set_float32_matmul_precision('high')
    score = validate(net,val,flights) if val is not None else ck["score"]
    np.testing.assert_allclose(score,ck['score'],atol=2e-5,rtol=.0005)
    torch.set_float32_matmul_precision('highest')
    paths = forecast(net,h,u,'cuda')
    row = dict(network=m,variant=v,seed=s,new=groups[m,v]!="reuse",seconds=curve.seconds.iloc[-1],base=cfg['base'],gpu=cfg['gpu'],
               parameters=cfg['parameters'],updates=int(curve.updates.iloc[-1]),epoch=ck['epoch'],
               loss=ck['score'],replay=score,path=os.path.relpath(path,HERE),
               sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(m,v,s,ck['epoch'],score,flush=True)
    return row,paths


HIST='historical_holdout'

def support(pop):
    native=archives.population(pop)[0]
    ids=pd.read_parquet(projection.RES/pop/'windows.parquet')
    assert ids.window.is_unique
    assert (ids.flight.nunique(),len(ids))==tuple(projection.CFG['populations'][pop])
    files=json.loads((projection.RES/pop/'inputs.json').read_text())['files']
    raw=pd.read_parquet(native/'windows.parquet')
    pd.testing.assert_frame_equal(ids[raw.columns],raw)
    if pop==HIST:
        assert sorted(ids.flight.unique())==projection.archive.roster(pop)[0]
    for name in ['hRAW.npy','u.npy','windows.parquet',*(t+'.npz' for t in ids.trace.unique())]:
        p=native/name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==files[projection.rel(p)]
    h,u=[np.load(native/f) for f in ('hRAW.npy','u.npy')]
    val=None
    if pop==DEV:
        ref=pd.read_parquet(CACHE/'validation/windows.parquet')
        pd.testing.assert_frame_equal(ids[ref.columns],ref)
        val=[torch.tensor(x,device='cuda') for x in model_data.inputs('validation','C1',100)]
        np.testing.assert_array_equal(h,val[0].cpu().numpy())
        np.testing.assert_array_equal(u,val[2].cpu().numpy())
    return native,ids,h,u,val

def batch(pop,js,native,ids,h,u,val):
    for j in js:
        if groups[j[:2]]!='reuse':
            assert complete(j)
    rows,paths=zip(*(replay(j,val,ids.flight.to_numpy(),h,u) for j in js))
    _,scores,checks=projection.score(pop,native,ids,np.stack(paths,axis=2),'access')
    print(checks,flush=True)
    for ext in ['scores','coeff']:
        (LOCAL/pop/f'access_{ext}.npy').unlink()
    if pop==DEV:
        pd.testing.assert_frame_equal(pd.read_parquet(LOCAL/pop/'access_keys.parquet'),
                                      pd.read_parquet(sibling(13)/'cache/development/old_keys.parquet'))
    tables=[]
    for i,(m,v,s) in enumerate(js):
        for k,a in enumerate(AXES):
            data=pd.DataFrame(scores[:,k,i,[0,2,3]],columns=['full','slow','fixed'])
            tables.append(data.groupby(ids.flight).mean().reset_index().assign(network=m,variant=v,seed=s,axis=a))
    return pd.DataFrame(rows),pd.concat(tables,ignore_index=True)

def evaluate(group):
    torch.set_num_threads(1)
    pop=HIST if group==HIST else DEV
    if pop==HIST:
        assert (R/'confirm.csv').exists()
        selected=pd.read_csv(R/'selection.csv').query('selected')
        js=jobs('reuse')+jobs('fixed')+[(r.network,r.variant,s) for r in selected.itertuples() for s in SEEDS]
    else:
        js=jobs(group)
    data=support(pop)
    chunks=[]
    for i in range(0,len(js),12):
        chunk=js[i:i+12]
        dest=LOCAL/f'{group}_{i}.pkl'
        if not dest.exists():
            res=batch(pop,chunk,*data)
            pd.to_pickle(res,dest.with_suffix('.tmp'))
            dest.with_suffix('.tmp').replace(dest)
        meta,df=pd.read_pickle(dest)
        assert list(zip(meta.network,meta.variant,meta.seed))==chunk
        for r in meta.itertuples():
            assert hashlib.sha256((HERE/r.path).read_bytes()).hexdigest()==r.sha256
        chunks.append((meta,df))
    members,out=[pd.concat(items,ignore_index=True) for items in zip(*chunks)]
    x=out.set_index(KEY,verify_integrity=True)
    assert len(x)==len(js)*6*data[1].flight.nunique()
    if group=='reuse':
        ref=pd.read_parquet(HERE.parent/'periodic_architecture_v19/flight_seed.parquet').set_index(KEY)
        np.testing.assert_allclose(x.loc[ref.index,ref.columns],ref,rtol=1e-5,atol=1e-7)
    out.to_parquet(R/f'{group}.parquet',index=False)
    if pop==DEV:
        members.to_csv(R/f'{group}.csv',index=False)

if __name__=='__main__':
    evaluate(sys.argv[1])
