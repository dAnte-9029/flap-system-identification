from pathlib import Path
import os,sys,json,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'periodic_architecture_v14'))
from base14 import AXES, SEEDS, POPS, DEV, HIST, TOL, checked, diag, archives, old, sibling, digest, strict, archive, model_data
from loss14 import kernel
import torch,numpy as np,pandas as pd,yaml
from types import SimpleNamespace
from prepare import clocks
sys.path.insert(0,str(old(9)/'e7'))
from analyze import beats,design
O=D/'results';C=D/'cache';V=old(14)/'results'
os.environ.update(FLAP_PERIODIC_RUN_DIR=str(C),MPLCONFIGDIR=str(C/'mpl'))
cfg=yaml.safe_load((D/'research.yaml').read_text())
assert cfg['tolerance']==TOL and cfg['axes']==AXES and cfg['seeds']==SEEDS and cfg['populations']==POPS
models=cfg['models']
conditions=sum([cfg[k] for k in ('E22','E23','E24')],[])
torch.set_num_threads(1)
torch.set_float32_matmul_precision('highest')

def sha(x):
    return hashlib.sha256(x).hexdigest()
def atom(p,write):
    p.parent.mkdir(exist_ok=True,parents=True)
    q=p.with_name(p.name+'.tmp')
    with q.open('wb') as f:write(f)
    q.replace(p)
def dump(p,x):
    atom(p,lambda f:f.write((json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()))
def sources():
    files=[D/'research.yaml',*D.glob('*.py'),old(14)/'loss14.py',old(1)/'prepare.py',old(9)/'e7/analyze.py',old(8)/'diagnostics.py',old(2)/'learner.py',D.parent/'controlled_slow_fast_v1/backbones.py']
    return {os.path.relpath(p,D):digest(p) for p in sorted(files)}
def ident(m,s):return f'{m}_C1_{s}_n100'
def load_models(pop):
    table=pd.read_csv(V/'members.csv').set_index('id',verify_integrity=True)
    legacy=archives.members().set_index('id')
    nets={};rows=[]
    scales=json.loads((V/'data.json').read_text())
    for m in models:
        for s in SEEDS:
            name=ident(m,s);r=table.loc[name]
            assert (r.architecture,r.configuration,r.seed,r.train_steps)==(m,'C1',s,100)
            choices=[sibling(14)/'cache/frozen'/(name+'.pt'),Path(r.path),legacy.loc[name,'path']]
            path=next(p for p in choices if p.is_file()) if pop==DEV else choices[-1]
            assert digest(path)==r.weight_sha256==legacy.loc[name,'sha256']
            ck=torch.load(path,map_location='cpu',weights_only=True)
            assert ck['epoch']==r.selected_epoch
            net=diag.model_for(SimpleNamespace(path=path,model=m),'cpu')
            assert not net.training and sum(p.numel() for p in net.parameters())==r.parameters
            h=hashlib.sha256()
            for key,x in net.state_dict().items():
                assert torch.equal(x,ck['state'][key]) and torch.isfinite(x).all()
                h.update(key.encode());h.update(x.numpy().tobytes())
            for key in ['mean','scale']:
                np.testing.assert_array_equal(getattr(net,key),json.loads(r[key]))
                np.testing.assert_array_equal(getattr(net,key),scales[key])
            nets[m,s]=net
            rows.append(dict(id=name,path=str(path),epoch=ck['epoch'],sha256=r.weight_sha256,loaded=h.hexdigest(),
                             mean=r['mean'],scale=r.scale,parameters=int(r.parameters)))
    return nets,rows
def inputs15(pop):
    native,ids,_,prov=checked(pop)
    pd.testing.assert_frame_equal(ids,pd.read_parquet(V/f'{pop}_windows.parquet'))
    assert prov['files']==json.loads((V/f'{pop}_sources.json').read_text())['files']
    assert not ids.duplicated(['flight','segment_id','decision_us']).any()
    raw=np.load(native/'hRAW.npy');u=np.load(native/'u.npy')
    assert raw.shape==(len(ids),21,16) and u.shape==(len(ids),100,4)
    assert np.isfinite(raw).all() and np.isfinite(u).all()
    source=native.parents[1]/'source'
    meta=pd.DataFrame(json.loads((source/'flight_provenance.json').read_text())).set_index('flight_id')
    enc=pd.read_parquet(source/f'native_encoder_count_{native.name}.parquet').groupby('flight_id')
    clock={f:clocks(enc.get_group(f),meta.loc[f,'transmission_ratio']) for f in ids.flight.unique()}
    prov['ratios']=meta.transmission_ratio.to_dict()
    return native,ids,raw,u,clock,prov
if __name__=='__main__':
    import subprocess
    assert subprocess.check_output(['git','log','-1','--format=%H','--','PLAN.md'],cwd=D,text=True).strip()==cfg['plan']
    _,rows=load_models(DEV)
    for k,x in zip(['mean','scale'],model_data.stats('C1')):
        np.testing.assert_array_equal(x,json.loads(rows[0][k]))
    native,ids,raw,u,clock,prov=inputs15(DEV)
    print(ids.columns,len(ids),native,torch.__version__)
    dump(O/'preflight.json',dict(plan=cfg['plan'],members=rows,python=sys.version,torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,native=str(native)))
