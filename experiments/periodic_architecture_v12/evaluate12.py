"""Selection audit, autonomous predictions and the sole frozen supplementary replay."""
from variants import *
from projection import score

BEST='best_through_144.pt'
LAST='epoch_144.pt'


def load_net(path,name,variant,seed,device):
    ck=torch.load(path,weights_only=True,map_location='cpu')
    state=ck['state']
    assert ck['arm']=='C1' and ck['seed']==seed and ck['model']==name
    args=(state['mean'],state['scale'])
    if variant in ('MLP','RU'):
        net=model_data.ExplicitPredictor(name,*args)
    else:
        net=construct(name,variant,seed,*args)
    net.load_state_dict(state,strict=True)
    return net.to(device).eval(),ck


@torch.inference_mode()
def validate(net,val,flights):
    scores=np.concatenate([model_data.native_loss(net,[x[i:i+256] for x in val]).cpu().numpy()
                           for i in range(0,len(flights),256)])
    return float(pd.Series(scores).groupby(flights).mean().mean())


def inventory():
    for name,expected in json.loads((RES/'training_code.json').read_text()).items():
        assert digest(HERE/name)==expected
    init=pd.read_csv(RES/'initial.csv').set_index('id')
    ref=pd.read_csv(RES/'baseline.csv')
    torch.set_float32_matmul_precision('high')
    torch.set_num_threads(1)
    records=[];curves=[]
    val={}
    flights=pd.read_parquet(study.CACHE/'validation/windows.parquet').flight.to_numpy()
    for row in ref.itertuples():
        torch.cuda.set_device(row.gpu)
        device=torch.device('cuda',row.gpu)
        assert str(torch.cuda.get_device_properties(device).uuid)==row.uuid
        if row.gpu not in val:
            val[row.gpu]=[torch.tensor(x,device=device) for x in model_data.inputs('validation','C1',100)]
        for v in (['MLP'] if row.model=='mlp' else ['RU',*CFG['train']]):
            uid=make_id(row.model,v,row.seed)
            new=v in CFG['train']
            folder=LOCAL/'members'/uid if new else (HERE/row.path).parent
            cfg=json.loads((folder/'config.json').read_text())
            assert cfg['model']==row.model and cfg['seed']==row.seed and cfg['arm']=='C1'
            assert cfg['uuid']==row.uuid and cfg['gpu']==row.gpu
            assert cfg['batch']==256 and cfg['updates_per_epoch']==41 and cfg['selection']==CFG['selection']
            curve=pd.read_csv(folder/'curve.csv')
            assert len(curve)==144 and np.array_equal(curve.updates,np.arange(1,145)*41)
            strict(curve.lr,[study.rate(e) for e in range(1,145)])
            assert (curve.parameter_delta>0).all() and np.isfinite(curve.values).all()
            curves.append(curve.assign(member=uid))
            record=dict(member=uid,network=row.model,variant=v,seed=row.seed,new=new,gpu=row.gpu,uuid=row.uuid,
                        base=cfg['base'],parameters=cfg['parameters'],plateau=study.plateau(curve.validation.to_list()),
                        updates=5904,batch_sha256=row.batch_sha256,seconds=curve.seconds.iloc[-1],
                        median_129_136=curve.validation.iloc[-16:-8].median(),median_137_144=curve.validation.iloc[-8:].median())
            if new:
                receipt=json.loads((folder/'complete.json').read_text())
                assert receipt['order']==row.batch_sha256 and receipt['initial']==init.loc[uid,'initial']
                assert receipt['best_epoch']==curve.validation.argmin()+1
            for file,tag,i in [(BEST,'selected',curve.validation.argmin()),(LAST,'last',143)]:
                path=folder/file
                net,ck=load_net(path,row.model,v,row.seed,device)
                sha=digest(path)
                assert ck['epoch']==i+1
                if new:assert sha==receipt['weight' if tag=='selected' else 'last']
                elif tag=='selected':assert sha==row.sha256
                assert sum(p.numel() for p in net.parameters())==cfg['parameters']
                strict(ck['score'],curve.validation[i])
                for stat,orig in zip((net.mean,net.scale),model_data.stats('C1')):
                    np.testing.assert_array_equal(stat.cpu().numpy(),orig)
                replay=validate(net,val[row.gpu],flights)
                np.testing.assert_allclose(replay,ck['score'],atol=TOL['native'][0],rtol=TOL['native'][1])
                record.update({tag+'_path':rel(path),tag+'_sha256':sha,tag+'_epoch':i+1,
                               tag+'_loss':ck['score'],tag+'_replay':replay})
            records.append(record)
            print(uid,record['selected_epoch'],record['selected_loss'],record['last_loss'],flush=True)
    df=pd.DataFrame(records)
    assert len(df)==df.member.nunique()==27 and df.new.sum()==18
    df.to_csv(RES/'models.csv',index=False)
    pd.concat(curves,ignore_index=True).to_csv(RES/'curves.csv',index=False)


def signatures():
    return {rel(p):digest(p) for p in sorted([*HERE.glob('*.py'),HERE/'research.yaml',HERE/'PLAN.md',
            RES/'near_zero.json',RES/'development.md',RES/'models.csv',RES/'curves.csv',RES/'amplitude_cuts.json',
            RES/DEV/'primary.csv',RES/DEV/'predictions.csv',RES/DEV/'verification.json',
            RES/'training_code.json',RES/'data.json',RES/'initial.csv',RES/'baseline.csv'])}


def freeze():
    path=RES/'freeze.json'
    assert not path.exists()
    dump(path,signatures())


def predict(pop):
    if pop==HIST:assert json.loads((RES/'freeze.json').read_text())==signatures()
    native,ids,models,prov=checked(pop)
    out=RES/pop
    pd.testing.assert_frame_equal(ids,pd.read_parquet(out/'windows.parquet'))
    assert prov==json.loads((out/'inputs.json').read_text())
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    h=np.load(native/'hRAW.npy')
    u=np.load(native/'u.npy')
    records=[];paths=[]
    table=pd.read_csv(RES/'models.csv')
    assert table.new.sum()==18 and table.member.is_unique
    for row in table.itertuples():
        if not row.new:
            r,path=models[f'{row.network}_C1_{row.seed}_n100']
            assert row.selected_sha256==r.sha256 and row.uuid==r.uuid
            y=np.load(path)
        else:
            path=LOCAL/pop/(row.member+'.npy')
            torch.cuda.set_device(row.gpu)
            device=torch.device('cuda',row.gpu)
            assert str(torch.cuda.get_device_properties(device).uuid)==row.uuid
            weight=HERE/row.selected_path
            assert digest(weight)==row.selected_sha256
            if path.exists():
                # An interrupted scoring pass must never repeat a supplementary inference.
                assert digest(path)==path.with_suffix('.sha256').read_text()
                y=np.load(path)
            else:
                net,ck=load_net(weight,row.network,row.variant,row.seed,device)
                assert ck['epoch']==row.selected_epoch
                y=forecast(net,h,u,device)
                np.save(path,y)
                path.with_suffix('.sha256').write_text(digest(path))
        np.testing.assert_allclose(y[:,0],h[:,-1,:6],atol=2e-6)
        records.append(dict(member=row.member,path=rel(path),sha256=digest(path),windows=len(y),weight=row.selected_sha256))
        paths.append(y)
        print(pop,row.member,len(y),flush=True)
    pd.DataFrame(records).to_csv(out/'predictions.csv',index=False)
    truth,values,checks=score(pop,native,ids,np.stack(paths,axis=2),'matrix')
    pd.testing.assert_frame_equal(truth,pd.read_parquet(LOCAL/pop/'truth.parquet'),atol=TOL['identity'],rtol=0)
    old_names=json.loads((out/'native.json').read_text())['members']
    previous=np.load(LOCAL/pop/'old_scores.npy',mmap_mode='r')
    checks['reused_max']=max(strict(values[:,:,r.Index],previous[:,:,old_names.index(f'{r.network}_C1_{r.seed}_n100')])
                             for r in table.itertuples() if not r.new)
    dump(out/'projection.json',checks)
    print(checks)
