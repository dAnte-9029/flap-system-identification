"""Check selected losses on original hardware using V3 and the V14 average."""
from loss14 import *
from types import SimpleNamespace

@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    flights=pd.read_parquet(study.CACHE/'validation/windows.parquet').flight.to_numpy()
    baseline=pd.read_csv(old(12)/'results/baseline.csv')
    original=weights()
    records=[]
    for gpu in [0,1]:
        torch.cuda.set_device(gpu)
        device=torch.device('cuda',gpu)
        val=[torch.tensor(v,device=device) for v in data('validation')]
        for m,s in itertools.product(nets,SEEDS):
            if study.physical_gpu(m,s)!=gpu:continue
            name=f'{m}_{s}'
            ref=original.loc[f'{m}_C1_{s}_n100']
            cfg=json.loads((O/name/'config.json').read_text())
            assert cfg['reference']['uuid']==str(torch.cuda.get_device_properties(device).uuid)
            assert set(baseline.query('gpu==@gpu and seed==@s').batch_sha256)=={cfg['batches']}
            for f,h in cfg['code'].items():assert digest(D/f)==h
            torch.manual_seed(s)
            fresh=model_data.ExplicitPredictor(m,*map(torch.tensor,model_data.stats('C1')))
            assert state_hash(fresh)==cfg['initial']
            targets={'original':Path(ref.path),'original_last':Path(ref.path).with_name('epoch_144.pt')}
            targets.update({k:C/name/(k+'.pt') for k in ('raw','joint','last')})
            for label,file in targets.items():
                ck=torch.load(file,map_location='cpu',weights_only=True)
                net=diag.model_for(SimpleNamespace(model=m,path=file),device)
                chunks=[]
                for i in range(0,len(flights),256):
                    b=[v[i:i+256] for v in val]
                    v3=model_data.native_loss(net,b[:9])
                    raw,avg=terms(net,b)
                    assert torch.equal(v3,raw)
                    chunks.append(torch.stack([raw,raw+avg],1).cpu().numpy())
                raw,joint=[float(pd.Series(x).groupby(flights).mean().mean()) for x in np.concatenate(chunks).T]
                diff=abs(ck['score']-raw)
                np.testing.assert_allclose(raw,ck['score'],atol=2e-5,rtol=5e-4)
                if 'joint' in ck:strict(joint,ck['joint'])
                records.append(dict(model=m,seed=s,label=label,epoch=ck['epoch'],raw=raw,joint=joint,raw_diff=diff,weight=digest(file)))
            print(name,'validation verified',flush=True)
    pd.DataFrame(records).to_csv(O/'validation_check.csv',index=False)
if __name__=='__main__':check()
