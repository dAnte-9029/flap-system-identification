"""Replay selected networks on the V12 development support only."""
from access import (HERE, LOCAL, OLD, CONFIG, SEEDS, JOBS, CACHE, folder, sibling,
                    source, build, torch, np, pd, model_data, sys, os, json, hashlib)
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
J = [(m,v,s) for m in CONFIG for v in CONFIG[m] for s in SEEDS]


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
    score = validate(net,val,flights)
    np.testing.assert_allclose(score,ck['score'],atol=2e-5,rtol=.0005)
    torch.set_float32_matmul_precision('highest')
    paths = forecast(net,h,u,'cuda')
    row = dict(network=m,variant=v,seed=s,new=j in JOBS,base=cfg['base'],gpu=cfg['gpu'],
               parameters=cfg['parameters'],updates=int(curve.updates.iloc[-1]),epoch=ck['epoch'],
               loss=ck['score'],replay=score,path=os.path.relpath(path,HERE),
               sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(m,v,s,ck['epoch'],score,flush=True)
    return row,paths


def evaluate(jobs):
    torch.set_num_threads(1)
    native = archives.population(DEV)[0]
    ids = pd.read_parquet(projection.RES/DEV/'windows.parquet')
    train_val = pd.read_parquet(CACHE/'validation/windows.parquet')
    pd.testing.assert_frame_equal(ids[train_val.columns],train_val)
    assert len(ids)==2851 and ids.flight.nunique()==27
    h,u = [np.load(native/f) for f in ('hRAW.npy','u.npy')]
    val = [torch.tensor(x,device='cuda') for x in model_data.inputs('validation','C1',100)]
    np.testing.assert_array_equal(h,val[0].cpu().numpy())
    np.testing.assert_array_equal(u,val[2].cpu().numpy())
    rows,paths = zip(*(replay(j,val,ids.flight.to_numpy(),h,u) for j in jobs))
    _,scores,checks = projection.score(DEV,native,ids,np.stack(paths,axis=2),'access')
    print(checks)
    pd.testing.assert_frame_equal(pd.read_parquet(LOCAL/DEV/'access_keys.parquet'),
                                  pd.read_parquet(sibling(13)/'cache/development/old_keys.parquet'))
    tables=[]
    for i,(m,v,s) in enumerate(jobs):
        for k,a in enumerate(AXES):
            data=pd.DataFrame(scores[:,k,i,[0,2,3]],columns=['full','slow','fixed'])
            tables.append(data.groupby(ids.flight).mean().reset_index().assign(network=m,variant=v,seed=s,axis=a))
    out=pd.concat(tables,ignore_index=True).set_index(KEY,verify_integrity=True)
    old=pd.read_parquet(sibling(13)/'results/e15.parquet').query("network in ['tcn','transformer']").copy()
    old.loc[old.network=='tcn','variant']='Multi'
    ref=old.set_index(KEY)[out.columns]
    np.testing.assert_allclose(out.loc[ref.index],ref,rtol=1e-5,atol=1e-7)
    if jobs==J:
        assert sum(r['updates'] for r in rows if r['new'])==88560
        pd.DataFrame(rows).to_csv(HERE/'members.csv',index=False)
        out.reset_index().to_parquet(HERE/'flight_seed.parquet',index=False)

if __name__=='__main__':
    evaluate(J)
