from pathlib import Path
import os, sys, hashlib, shutil, itertools, json
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
LOCAL = HERE / 'local'
LOCAL.mkdir(exist_ok=True)
def sibling(v):
    return HERE.parents[2]/f'periodic-dynamics-architecture-comparison-v{v}/experiments/periodic_architecture_v{v}'
BASE = sibling(3)/'results'
os.environ.update(FLAP_PERIODIC_RUN_DIR=str(LOCAL), FLAP_PERIODIC_NATIVE_CACHE=str(BASE/'native'))
sys.path.insert(0, str(HERE.parent/'periodic_architecture_v3'))
import train, model_data, torch, numpy as np, pandas as pd
from common import registry, SEEDS
from study import CACHE
from learner import ExplicitPredictor

D = dict(Multi=[1,2,4,8], Short=[1]*4, Coarse=[3,4,4,4])
L = dict(Multi=[0,1,3,7,15], Short=list(range(5)), Coarse=[0,4,8,11,15], Full=list(range(32)))
CONFIG = dict(transformer=L, tcn=D)
OLD = dict(transformer='Full', tcn='Multi')
import subprocess
R=HERE/'results'
V19=HERE.parents[2]/'periodic-v19/experiments/periodic_architecture_v19'
archive=pd.read_csv(HERE.parent/'periodic_architecture_v19/members.csv').set_index(['network','variant','seed'],verify_integrity=True)
T,F='tcn','transformer'
groups={(m,v):'reuse' for m in CONFIG for v in CONFIG[m]}
for m,g,items in [
    (T,30,[[1,1,2,2],[1,1,2,4],[1,2,3,6]]),
    (F,30,[[0,1,2,3,6],[0,1,2,4,8],[0,1,3,6,12]]),
    (T,31,[[2,3,4,6],[1,6,4,4]]),
    (F,31,[[0,2,5,9,15],[0,3,6,10,15],[0,6,8,11,15],[0,1,10,12,15],[0,4,10,12,15]]),
    (T,32,[[2,4,1,8],[4,8,1,2],[8,4,2,1],[1,6,2,6],[1,2,6,6]])]:
    for i,p in enumerate(items,1):
        v=f'E{g}_{i}'
        CONFIG[m][v]=p
        groups[m,v]='fixed'
pairs={}
for file in sorted(R.glob('round*.json')):
    for v,(m,p,ref) in json.loads(file.read_text()).items():
        assert v not in CONFIG[m]
        CONFIG[m][v]=p
        groups[m,v]=file.stem
        pairs[m,v]=ref

def jobs(group):
    if group=='confirm':
        sel=pd.read_csv(R/'selection.csv')
        return [(r.network,r.variant,s) for s in SEEDS[1:] for r in sel.itertuples() if r.selected]
    return [(m,v,s) for s in (SEEDS if group in ('fixed','reuse') else [17])
            for (m,v),g in groups.items() if g==group]

def folder(m,v,s):
    return LOCAL/f'{m}_{v}_{s}'

def source(m,v,s):
    if groups[m,v]=='reuse':
        r=archive.loc[(m,v,s),:]
        p=V19/r.path
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r.sha256
        return p
    return folder(m,v,s)/'best_through_144.pt'

def layers(m,p):
    if m==T:
        assert len(p)==4 and all(1<=d<=10 for d in p)
        return [[0,d,2*d] for d in p]
    a=p if isinstance(p[0],list) else [p,p]
    assert len(a)==2 and all(l==sorted(set(l)) and l[0]==0 and l[-1]<=31 for l in a)
    return a

def info(m,p):
    reach={0}
    ls=layers(m,p)
    for l in ls:
        reach={i+j for i in reach for j in l}
    return dict(layers=ls,span_ms=20*max(reach),nearest_ms=20*min(reach-{0}),
                count=len(reach),first_two_ms=20*sum(map(max,ls[:2])),reach=sorted(reach))

def build(m,v,mean,scale):
    net=ExplicitPredictor(m,mean,scale)
    p=CONFIG[m][v]
    for a,l in zip(net.encoder.layers,layers(m,p),strict=True):
        if m==T:
            a.dilation=l[1]
        elif v!='Full':
            i=torch.arange(121)
            a.register_buffer('lag_mask',torch.isin(i[:,None]-i[None,:],torch.tensor(l)),persistent=False)
    return net

def probe(m,v,stats):
    net=build(m,v,*stats)
    assert sum(t.numel() for t in net.parameters())=={T:33564,F:34222}[m]
    enc=net.encoder
    x=torch.randn(2,121,enc.width,requires_grad=True)
    full=x
    for a in enc.layers:
        full=a.initialize(full)[0] if m==T else a(full)[0]
    grad=torch.autograd.grad(full[:,90,0].sum(),x)[0]
    assert sorted(90-i for i in grad.abs().sum((0,2)).nonzero().flatten().tolist())==info(m,CONFIG[m][v])['reach']
    with torch.no_grad():
        z=x[:,:21]
        caches=[]
        for a in enc.layers:
            z,c=a.initialize(z) if m==T else a(z)
            caches.append(c)
        torch.testing.assert_close(z,full[:,:21])
        for j in range(21,121):
            z=x[:,j] if m==T else x[:,j:j+1]
            for k,a in enumerate(enc.layers):
                z,caches[k]=a.step(z,caches[k]) if m==T else a(z,caches[k])
            torch.testing.assert_close(z.reshape(2,1,-1),full[:,j:j+1],atol=5e-6,rtol=1e-5)

def check(group):
    torch.manual_seed(17)
    assert registry('velocity_rate')[0]=='velocity_rate_multistep_v1'
    assert len(jobs('fixed'))==54 and len(jobs('reuse'))==21 and len(pairs)<=60
    assert [sum(v.startswith(f'E{i}_') for m,v in groups) for i in (30,31,32)]==[6,7,5]
    flights=[]
    for part,n in [('train',10383),('validation',2851)]:
        ids=pd.read_parquet(CACHE/part/'windows.parquet')
        assert len(ids)==n and ids.window.is_unique
        flights.append(set(ids.flight))
    assert not flights[0]&flights[1] and len(flights[1])==27
    stats=list(map(torch.tensor,model_data.stats('C1')))
    if group=='fixed':
        for j in jobs('reuse'):
            source(*j)
        D['boundary']=[10]*4
        probe(T,'boundary',stats)
        del D['boundary']
    rows=[]
    for (m,v),g in groups.items():
        p=CONFIG[m][v]
        ref=pairs.get((m,v),OLD[m])
        assert ref in CONFIG[m]
        rows.append(dict(network=m,variant=v,group=g,config=p,reference=ref,**info(m,p)))
        if g==group or (group=='fixed' and g=='reuse'):
            probe(m,v,stats)
    assert len({(r['network'],str(r['layers'])) for r in rows})==len(rows)
    pd.DataFrame(rows).to_csv(R/'configs.csv',index=False)
    for key in ['data_ready.json','interface_check.json']:
        shutil.copyfile(BASE/key,LOCAL/key)
    print('verified',group,len(jobs(group)),flush=True)

def complete(j):
    dest=folder(*j)
    f=dest/'stage_144.json'
    m,v,s=j
    identity=dict(model=m,variant=v,seed=s,layers=layers(m,CONFIG[m][v]))
    path=dest/'access.json'
    if path.exists():
        assert json.loads(path.read_text())==identity
    else:
        assert not dest.exists()
        dest.mkdir()
        path.write_text(json.dumps(identity))
    if not f.exists():
        return False
    stage=json.loads(f.read_text())
    curve=pd.read_csv(dest/'curve.csv')
    ck=torch.load(source(*j),weights_only=True,map_location='cpu')
    assert stage['epoch']==len(curve)==144 and stage['updates']==5904
    assert stage['best_epoch']==ck['epoch']==curve.validation.argmin()+1
    assert stage['best']==ck['score'] and (ck['model'],ck['seed'],ck['arm'])==(m,s,'C1')
    return True

def launch(group):
    check(group)
    todo=jobs(group)
    assert todo and len(todo)<= (54 if group=='fixed' else 24 if group=='confirm' else 60)
    pending=iter([j for j in todo if not complete(j)])
    def worker(gpu):
        for j in pending:
            print('start',gpu,j,flush=True)
            with (LOCAL/(folder(*j).name+'.log')).open('a') as out:
                rc=subprocess.call([sys.executable,'-u',__file__,'fit',group,*map(str,j),str(gpu)],stdout=out,stderr=subprocess.STDOUT)
            print('exit',j,rc,flush=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(worker,[0,1]))
    assert all(complete(j) for j in todo)

if __name__=='__main__':
    torch.set_num_threads(1)
    action,group=sys.argv[1:3]
    if action=='fit':
        m,v,s,gpu=sys.argv[3:]
        j=m,v,int(s)
        assert j in jobs(group) and group!='reuse' and not complete(j)
        train.member=lambda *args:folder(*j)
        train.ExplicitPredictor=lambda name,mean,scale:build(name,v,mean,scale)
        train.fit(m,'C1',int(s),100,int(gpu),144)
        assert complete(j)
    else:
        {'check':check,'launch':launch}[action](group)
