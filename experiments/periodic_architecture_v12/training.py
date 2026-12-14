"""Run the unmodified V3 fit function in a per-variant process."""
from variants import *
from concurrent.futures import ThreadPoolExecutor
import subprocess,shutil


def train_one(name,v,seed):
    import train as v3
    assert Path(v3.__file__).resolve()==old(3)/'train.py'
    assert name in R and v in CFG['train'] and seed in SEEDS
    gpu=study.physical_gpu(name,seed)
    ident=make_id(name,v,seed)
    base=pd.read_csv(RES/'initial.csv').set_index('id').loc[ident]
    ref=pd.read_csv(RES/'baseline.csv').set_index('id').loc[base.reference]
    assert gpu==ref.gpu and str(torch.cuda.get_device_properties(gpu).uuid)==ref.uuid
    folder=LOCAL/'members'/ident
    assert not folder.exists()
    def factory(model,mean,scale):
        assert model==name
        net=construct(name,v,seed,mean,scale)
        assert state_hash(net)==base.initial and state_hash(net,True)==base.shared
        return net

    # Intercept the original permutation call without changing the generator or the indices.
    order=hashlib.sha256()
    class Recorder:
        def __getattr__(self,key):return getattr(torch,key)
        def randperm(self,n,**kwargs):
            assert n==10383
            ix=torch.randperm(n,**kwargs)
            order.update(torch.cat([ix,ix[:256*41-n]]).cpu().numpy().tobytes())
            return ix

    v3.torch=Recorder()
    v3.member=lambda *args: folder
    v3.ExplicitPredictor=factory
    assert v3.OUT==LOCAL
    v3.fit(name,'C1',seed,100,gpu,144)
    stage=json.loads((folder/'stage_144.json').read_text())
    assert stage['updates']==5904 and order.hexdigest()==base.order==ref.batch_sha256
    assert not (folder/'complete.json').exists()
    dump(folder/'complete.json',dict(**stage,id=ident,order=order.hexdigest(),initial=base.initial,
         shared=base.shared,weight=digest(folder/'best_through_144.pt'),last=digest(folder/'epoch_144.pt')))
    print('verified',ident,stage,flush=True)


def launch():
    assert (RES/'initial.csv').exists() and (RES/'e12_check.md').exists()
    for k in ('data_ready.json','interface_check.json'):
        src=old(3)/'results'/k
        assert digest(src)==digest(sibling(3)/'results'/k)
        shutil.copyfile(src,LOCAL/k)
    for name in ['variants.py','training.py','setup12.py','research.yaml','results/data.json','results/initial.csv',
                 'results/baseline.csv','../periodic_architecture_v3/train.py','../periodic_architecture_v3/model_data.py']:
        assert (HERE/name).exists()
    dump(RES/'training_code.json',{name:digest(HERE/name) for name in [
        'variants.py','training.py','setup12.py','research.yaml','results/data.json','results/initial.csv',
        'results/baseline.csv','../periodic_architecture_v3/train.py','../periodic_architecture_v3/model_data.py']})
    def worker(gpu):
        for seed,name,v in itertools.product(SEEDS,R,CFG['train']):
            if study.physical_gpu(name,seed)!=gpu:continue
            ident=make_id(name,v,seed)
            print('starting',gpu,ident,flush=True)
            with (HERE/'logs'/(ident+'.log')).open('x') as log:
                subprocess.run([sys.executable,'-Bu',str(HERE/'training.py'),name,v,str(seed)],
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            print('finished',gpu,ident,flush=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(worker,(0,1)))


if __name__=='__main__':
    train_one(sys.argv[1],sys.argv[2],int(sys.argv[3]))
