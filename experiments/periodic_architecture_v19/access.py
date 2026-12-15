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
JOBS = [(m,v,s) for s in SEEDS for m in CONFIG for v in CONFIG[m] if v!=OLD[m]]
REF = pd.concat([pd.read_csv(sibling(13)/f'results/baseline{i}.csv') for i in range(2)]).set_index(['model','seed'])

def folder(m,v,s):
    return LOCAL/f'{m}_{v}_{s}'

def source(m,v,s):
    if v==OLD[m]:
        row = REF.loc[m,s]
        p = sibling(13)/row.path
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row.sha256
        return p
    return folder(m,v,s)/'best_through_144.pt'

def build(m,v,mean,scale):
    net = ExplicitPredictor(m,mean,scale)
    layers = net.encoder.layers
    if m=='tcn':
        assert [a.dilation for a in layers]==D['Multi']
        for a,d in zip(layers,D[v]):
            a.dilation=d
    elif v!='Full':
        for a in layers:
            i=torch.arange(121)
            mask=torch.isin(i[:,None]-i[None,:],torch.tensor(L[v]))
            a.register_buffer('lag_mask',mask,persistent=False)
    return net

def check():
    assert registry('velocity_rate')[0]=='velocity_rate_multistep_v1'
    assert len(JOBS)==15
    flights=[]
    for part,n in [('train',10383),('validation',2851)]:
        ids=pd.read_parquet(CACHE/part/'windows.parquet')
        assert len(ids)==n and ids.window.is_unique
        flights.append(set(ids.flight))
    assert not flights[0]&flights[1] and len(flights[1])==27
    data=[torch.tensor(x[:4]) for x in model_data.inputs('validation','C1',100)]
    h,y,u=data[:3]
    assert h.size(1)==21 and u.size(1)==100
    stats=list(map(torch.tensor,model_data.stats('C1')))
    for m,variants in CONFIG.items():
        base=ExplicitPredictor(m,*stats)
        for s in SEEDS:
            ck=torch.load(source(m,OLD[m],s),map_location='cpu',weights_only=True)
            assert (ck['model'],ck['arm'],ck['seed'])==(m,'C1',s)
            for key in ('mean','scale'):
                assert torch.equal(getattr(base,key),ck['state'][key])
            base.load_state_dict(ck['state'])
        for v in variants:
            net=build(m,v,*stats)
            net.load_state_dict(base.state_dict())
            with torch.no_grad():
                p=net(h,u,y)
                torch.testing.assert_close(net(h,u[:,:18],y),p[:,:19])
                if v==OLD[m]:
                    torch.testing.assert_close(p,base(h,u,y),rtol=0,atol=0)
                # Independent token inputs isolate encoder support from state feedback.
                enc=net.encoder
                x=torch.randn(2,42,enc.width)
                full=x
                for a in enc.layers:
                    full=a.initialize(full)[0] if m=='tcn' else a(full)[0]
                caches=[]
                z=x[:,:21]
                for a in enc.layers:
                    z,c=a.initialize(z) if m=='tcn' else a(z)
                    caches.append(c)
                torch.testing.assert_close(z,full[:,:21])
                for j in range(21,42):
                    z=x[:,j] if m=='tcn' else x[:,j:j+1]
                    for k,a in enumerate(enc.layers):
                        z,caches[k]=a.step(z,caches[k]) if m=='tcn' else a(z,caches[k])
                    torch.testing.assert_close(z.reshape(2,1,-1),full[:,j:j+1],atol=3e-6,rtol=1e-5)
            if v!=OLD[m]:
                loss=model_data.native_loss(net,data).mean()
                loss.backward()
                assert torch.isfinite(loss) and all(torch.isfinite(t.grad).all() for t in net.parameters())
            print(m,v,sum(t.numel() for t in net.parameters()))
    for key in ['data_ready.json','interface_check.json']:
        shutil.copyfile(BASE/key,LOCAL/key)

def one(m,v,s,gpu):
    dest=folder(m,v,s)
    train.member=lambda *args:dest
    train.ExplicitPredictor=lambda name,mean,scale:build(name,v,mean,scale)
    train.fit(m,'C1',s,100,gpu,144)
    assert json.loads((dest/'stage_144.json').read_text())['updates']==5904

def launch():
    import subprocess
    with ThreadPoolExecutor(2) as pool:
        def worker(gpu):
            for job in pending:
                m,v,s=job
                print('start',gpu,job,flush=True)
                with (LOCAL/(folder(*job).name+'.log')).open('a') as out:
                    subprocess.run([sys.executable,'-u',__file__,m,v,str(s),str(gpu)],stdout=out,stderr=subprocess.STDOUT,check=True)
        pending=iter([j for j in JOBS if not (folder(*j)/'stage_144.json').exists()])
        list(pool.map(worker,[0,1]))

if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='check':
        check()
    elif sys.argv[1]=='launch':
        launch()
    else:
        _,m,v,s,gpu=sys.argv
        assert (m,v,int(s)) in JOBS
        one(m,v,int(s),int(gpu))
