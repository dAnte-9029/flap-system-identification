from setup_far import *
import hashlib, json, subprocess
from unittest.mock import patch

BASE='21c2578d80a5317fcb515240b30f89f530e07f3e'
jobs=[(f,s) for f in range(3) for s in seeds]

def verify():
    out='experiments/mission_output/archive/'
    old='experiments/mission_angular_v16/'
    final='experiments/mission_final_v20/'
    expected=dict(traincache=[out+'train.csv.gz']+[out+'train_'+x+'.npy' for x in 'y u head phase pos psi'.split()],
        foldstats=[old+p.format(f) for f in range(3) for p in ['results/clock{}.json','weights/HistorySkipDenseHeadPhase_fold{}.pt']],
        weights=[final+f'weights/wide_{s}_fold{f}.pt' for f,s in jobs],
        predictions=[out+'oof_P0.npy']+[final+f'predictions/{a}_{s}_fold{f}.npy' for f,s in jobs for a in ('wide','Full','P2')])
    for alias,names in expected.items():
        root=ASSET/alias
        def check(name):
            p=root/name
            assert p.resolve()==p and os.statvfs(p).f_flag & os.ST_RDONLY
            return p
        m=json.loads(check('manifest.json').read_text())
        assert m['base']==BASE and m['split']=='train' and set(m['files'])==set(names)
        for name,meta in m['files'].items():
            p=check(Path(name).name)
            size=p.stat().st_size
            assert size==meta['size']
            h=hashlib.sha1(f'blob {size}\0'.encode())
            with p.open('rb') as file:
                while chunk:=file.read(1048576):
                    h.update(chunk)
            assert h.hexdigest()==meta['blob']==subprocess.check_output(['git','rev-parse',BASE+':'+name],text=True).strip()

def data():
    b,r=v.data('train')
    assert len(r)==32086 and r.groupby(['date','flight']).ngroups==73
    assert r.date.nunique()==12 and sorted(r.fold.value_counts())==[6658,7756,17672]
    assert (r.date.map({d:i%3 for i,d in enumerate(sorted(r.date.unique()))})==r.fold).all()
    assert not r.duplicated(['key','idx']).any() and np.array_equal(r.index,np.arange(len(r)))
    assert v.array('train_phase').shape==(len(r),2)
    assert all(len(x)==len(r) and np.isfinite(x).all() for x in b.values())
    for x in b.values(): x.flags.writeable=False
    return b,r

def frozen(f,s):
    def read(folder,file):
        return torch.load(ASSET/folder/file,map_location='cpu',weights_only=True)
    a=read('foldstats',f'HistorySkipDenseHeadPhase_fold{f}.pt')
    clock=json.loads((ASSET/'foldstats'/f'clock{f}.json').read_text())
    c=read('weights',f'wide_{s}_fold{f}.pt')
    assert (c['seed'],c['fold'],c['arm'],c['step'])==(s,f,'wide',8000)
    assert c['clock']==clock
    torch.testing.assert_close(c['stats'],a['stats'],rtol=0,atol=0)
    with patch.object(phase_tcn,'settings',return_value=(a['stats'],clock)):
        model=v.wrapper(v.AB_PHASE,s,a['stats'],clock)
    model.net.load_state_dict(a['network'])
    return model,c

def prediction(a,f,s,ix):
    if a=='far':
        p=np.load(LOCAL/f'{s}_{f}.npy')
    elif a=='P0':
        assert s==17
        p=np.load(ASSET/'predictions/oof_P0.npy',mmap_mode='r')[ix]
    else:
        p=np.load(ASSET/'predictions'/f'{a}_{s}_fold{f}.npy',mmap_mode='r')
    assert p.shape==(len(ix),50,8) and np.isfinite(p).all()
    return p

@torch.no_grad()
def prefix(ref,b):
    args=v.fit.input_args(tr.take(b,slice(0,5)))
    base=ref(*args)
    for k in range(1,50):
        altered=[x.clone() for x in args]
        altered[2][:,26+k:]+=1
        torch.testing.assert_close(ref(*altered)[:,:k],base[:,:k],rtol=0,atol=1e-6)

def synthetic():
    e=torch.arange(800,dtype=torch.float64).reshape(2,50,8).requires_grad_()
    w=torch.arange(1,9)
    assert loss(e,w,0)==(e.square()*w).mean()
    assert loss(e,w)==sum((e[:,i]**2*w).sum() for i in range(25,50))/400
    loss(e,w).backward()
    assert not e.grad[:,:25].any() and (e.grad[:,25:]!=0).all()
    net=fit_final.build_arm('wide',17)
    assert sum(p.numel() for p in net.parameters())==61171
    h,t=torch.randn(3,26,13),torch.randn(3,50,7)
    with torch.no_grad():
        a=net(h,t)
        t[:,25:]+=10
        torch.testing.assert_close(a[:,:25],net(h,t)[:,:25])
if __name__=='__main__':
    synthetic()
