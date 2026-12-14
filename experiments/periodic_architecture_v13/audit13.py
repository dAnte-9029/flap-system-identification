from base13 import *
import subprocess


def check_data():
    path=old(3)/'results/input_hashes.csv'
    frozen=pd.read_csv(path).set_index('path').sha256
    files={}
    def verify(file):
        key=str(file.relative_to(sibling(3))) if file.is_relative_to(sibling(3)) else str(file)
        actual=digest(file)
        assert frozen[key]==actual,file
        files[rel(file)]=actual
    verify(study.EXT/'statistics.npz')
    manifest=ROOT/'dataset'/CFG['dataset']/'dataset_manifest.json'
    reg=archive.roster(DEV)[1]
    meta=pd.DataFrame(json.loads((manifest.parent/'flight_provenance.json').read_text()))
    info=dict(manifest=rel(manifest),sha256=digest(manifest),dataset=CFG['dataset'],phase=reg['config']['phase'],
              train_parent_sha256={k:v for k,v in reg['artifact_sha256'].items() if '_train.' in k})
    for part,n,k in [('train',10383,93),('validation',2851,27)]:
        base=study.CACHE/part
        for file in ['windows.parquet','hRAW.npy','hAVG.npy','u.npy']:
            verify(base/file)
        for ch,key in itertools.product('vw',['t','length','RAW']):
            verify(study.EXT/part/(key+ch+'.npy'))
        win=pd.read_parquet(base/'windows.parquet')
        assert win.window.is_unique and len(win)==n and win.flight.nunique()==k
        cover=pd.read_csv(old(2)/f'results/coverage_{part}.csv')
        roster=meta.query("split==@part and sampling_group=='main_50hz'")
        assert set(win.flight)<=set(roster.flight_id)
        assert win.flight.value_counts().to_dict()==cover.query('admitted>0').set_index('flight').admitted.to_dict()
        info[part]=dict(flights=win.flight.value_counts().to_dict(),zero_admitted=sorted(set(roster.flight_id)-set(win.flight)),
                        ratio=roster.transmission_ratio.unique().tolist())
        h,initial,u,*targets=model_data.inputs(part,'C1',100)
        assert h.shape==(n,21,16) and u.shape==(n,100,4) and np.array_equal(h[:,-1,:6],initial)
        for t,m,y in [targets[:3],targets[3:]]:
            assert (np.diff(t,axis=1)[m[:,1:]]>0).all() and t[m].min()>0 and t[m].max()<=2 and np.isfinite(y).all()
        if part=='train':
            mean,scale=model_data.stats('C1')
            np.testing.assert_array_equal(h.mean((0,1),dtype=float).astype('f'),mean)
            np.testing.assert_array_equal(h.std((0,1),dtype=float).clip(.05).astype('f'),scale)
        else:
            assert not set(info['train']['flights']).intersection(win.flight)
            native=inputs.archives.population(DEV)[0]
            pd.testing.assert_frame_equal(win,pd.read_parquet(native/'windows.parquet'))
            for file in ['hRAW.npy','u.npy']:
                np.testing.assert_array_equal(np.load(base/file),np.load(native/file))
    info.update(files=files,signature_table=digest(path),mean=mean.tolist(),scale=scale.tolist())
    dump(RES/'data.json',info)


def audit(g,actual=None):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    records=[];init=[]
    h,_,u,*_=model_data.inputs('validation','C1',100)
    mean,scale=map(torch.tensor,model_data.stats('C1'))
    checked_revisions=set()
    for r in inputs.archives.members().query("arm=='C1' and train_steps==100").itertuples():
        parent=r.path.parent
        cfg=json.loads((parent/'config.json').read_text())
        gpu=study.physical_gpu(r.model,r.seed)
        if gpu!=g:continue
        target=gpu if actual is None else actual
        torch.cuda.set_device(target)
        device=torch.device('cuda',target)
        assert r.device==cfg['gpu']==gpu and r.uuid==cfg['uuid']
        assert cfg['batch']==256 and cfg['updates_per_epoch']==41 and cfg['rollout_steps']==100
        assert cfg['selection']==CFG['selection'] and cfg['dataset']==CFG['dataset']
        assert cfg['parameters']==COUNT[r.model]
        if cfg['base'] not in checked_revisions:
            sources=[old(3)/'train.py',old(3)/'model_data.py',old(2)/'learner.py',old(2)/'protocol.py',
                     old(1)/'model.py',HERE.parent/'controlled_slow_fast_v1/backbones.py']
            subprocess.run(['git','diff','--exit-code',cfg['base'],'HEAD','--',*sources],check=True)
            checked_revisions.add(cfg['base'])
        curve=pd.read_csv(parent/'curve.csv')
        assert np.array_equal(curve.updates,np.arange(1,145)*41)
        strict(curve.lr,[study.rate(i) for i in range(1,145)])
        ck=torch.load(r.path,weights_only=True,map_location='cpu')
        assert ck['epoch']==curve.validation.argmin()+1 and digest(r.path)==r.sha256
        strict(ck['score'],curve.validation.min())
        net=inputs.diag.model_for(r,device)
        for k,x in [('mean',mean),('scale',scale)]:assert torch.equal(getattr(net,k).cpu(),x)
        assert sum(p.numel() for p in net.parameters())==cfg['parameters']
        y=forecast(net,h,u,device)
        path=inputs.archives.predictions(DEV,r.extra)/(r.id+'.npy')
        ref=np.load(path)
        np.testing.assert_allclose(y,ref,atol=TOL['forecast'][0],rtol=TOL['forecast'][1])
        order=hashlib.sha256()
        for ix in batches(r.seed,device):order.update(ix.cpu().numpy().tobytes())
        records.append(dict(id=r.id,model=r.model,seed=r.seed,gpu=target,uuid=str(torch.cuda.get_device_properties(device).uuid),source_gpu=gpu,source_uuid=r.uuid,path=rel(r.path),
                            sha256=r.sha256,epoch=ck['epoch'],score=ck['score'],base=cfg['base'],
                            forecast_max=float(abs(y-ref).max()),batch_sha256=order.hexdigest()))
        print(r.id,records[-1]['forecast_max'],flush=True)
        hist,cmd=[torch.tensor(x[:256],device=device) for x in (h,u)]
        epochs=[hashlib.sha256(ix.cpu().numpy().tobytes()).hexdigest() for ix in batches(r.seed,device)]
        ref='RU' if r.model in R else 'Full'
        for v in [ref]+(POOL if r.model in LEAD else ADD if r.model in R else []):
            torch.manual_seed(r.seed)
            fresh=construct(r.model,v,r.seed,mean,scale).to(device)
            with torch.no_grad():first=fresh(hist,cmd[:,:1],hist[:,-1,:6])
            if v==ref:
                shared={k:t for k,t in fresh.state_dict().items()}
                initial=state_hash(fresh)
                origin=first
            assert all(torch.equal(t,fresh.state_dict()[k]) for k,t in shared.items())
            if v not in ('PoolH','PoolBoth'):assert torch.equal(origin,first)
            init.append(dict(id=f'{r.model}_{v}_{r.seed}',reference=r.id,parameters=sum(p.numel() for p in fresh.parameters()),
                      initial=state_hash(fresh),shared=initial,order=order.hexdigest(),
                      first=hashlib.sha256(first.cpu().numpy().tobytes()).hexdigest(),epochs=' '.join(epochs)))
    pd.DataFrame(records).to_csv(RES/f'baseline{g}.csv',index=False)
    pd.DataFrame(init).to_csv(RES/f'initial{g}.csv',index=False)

from models13 import construct,COUNT
