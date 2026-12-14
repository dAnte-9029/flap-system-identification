"""Check identities against the committed V15 manifest before historical isolation."""
from e25 import *
import shutil


def stage(pop):
    root = V/'results'/pop
    info = json.loads((root/'inputs.json').read_text())
    bound = info['binding']
    token = hashlib.sha256(json.dumps(bound,sort_keys=True).encode()).hexdigest()
    assert {r['id'] for r in bound['members']}=={f'{m}_C1_{s}_n100' for m in models for s in seeds}
    refs = json.loads((V/'results/preflight.json').read_text())['members']
    for row,ref in zip(bound['members'],refs,strict=True):
        assert all(row[k]==ref[k] for k in row if k!='path')
    for k,h in bound['code'].items():
        assert digest(V/k)==h
    archive = ARCH/'cache'/pop
    frame = pd.read_csv(root/'cache.csv')
    idx = frame[frame.condition.isin(conditions)].copy()
    assert len(idx)==54 and idx.file.is_unique
    assert set(zip(idx.model,idx.seed,idx.condition))=={(m,s,k) for m in models for s in seeds for k in conditions}
    target = C/pop
    target.mkdir(exist_ok=True)
    for r in idx.itertuples():
        assert r.file==f'{r.model}_{r.seed}_{r.condition}.npz' and r.binding==token
        assert r.windows==pops[pop][3 if r.condition in ['input_H','input_N'] else 1]
        path = archive/r.file
        meta = path.with_suffix('.json')
        assert path.resolve()==path and meta.resolve()==meta
        assert json.loads(meta.read_text())==dict(file=r.file,binding=token,windows=r.windows,sha256=r.sha256)
        if pop!='development':
            assert digest(path)==r.sha256
            for p in [path,meta]:
                shutil.copyfile(p,target/p.name)
    idx.to_csv(O/pop/'reused.csv',index=False)
    sources = ['cache.csv','inputs.json','coverage.csv','cycles.parquet','flight_seed.parquet','effects.parquet']
    dump(O/pop/'index.json',dict(source=str(archive),reused=len(idx),restored=0,
         inputs={name:digest(root/name) for name in sources},binding=token,mask=bound['mask']))
    if pop!='development':
        paths = [D/k for k in ['research.yaml','e25.py','inventory.py','paired.py','native.py','run.py','fence.py','verify.py']]
        dump(O/'locked.json',{p.name:digest(p) for p in paths})
