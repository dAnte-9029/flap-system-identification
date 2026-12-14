"""Frozen E20 selections. Compare last epochs only to matched last epochs."""
import replay14 as rp
from base14 import *
import projection
from types import SimpleNamespace
import shutil

def freeze():
    records=[]
    matrix=weights()
    for m,s in itertools.product(nets,SEEDS):
        name=f'{m}_{s}'
        ref=matrix.loc[f'{m}_C1_{s}_n100']
        oldfile=Path(ref.path)
        baseline=pd.read_csv(oldfile.with_name('curve.csv'))
        assert baseline.validation.argmin()+1==ref.selected_epoch
        curve=pd.read_csv(O/name/'curve.csv')
        assert len(curve)==144 and np.isfinite(curve.values).all()
        for col in ['epoch','lr','updates']:strict(curve[col],baseline[col])
        done=json.loads((O/name/'done.json').read_text())
        for label,epoch in [('raw',curve.validation.argmin()+1),('joint',curve.joint.argmin()+1),('last',144),('original_last',144)]:
            p=C/name/(label+'.pt')
            if label=='original_last':shutil.copyfile(oldfile.with_name('epoch_144.pt'),p)
            else:assert [epoch,digest(p)]==done[label]
            ck=torch.load(p,map_location='cpu',weights_only=True)
            assert ck['epoch']==epoch
            strict(ck['score'],(baseline if label=='original_last' else curve).validation.iloc[epoch-1])
            for k in ['mean','scale']:np.testing.assert_array_equal(ck['state'][k],json.loads(ref[k]))
            records.append(dict(model=m,seed=s,selection=label,epoch=epoch,score=ck['score'],weight=str(p.relative_to(D)),sha256=digest(p)))
    pd.DataFrame(records).to_csv(O/'selection.csv',index=False)

def evaluate(pop):
    rp.init(pop)
    folder=rp.folder;res=rp.res
    records=[];frames=[];paths=[];labels=[]
    chosen=pd.read_csv(O/'selection.csv')
    assert len(chosen)==24 and not chosen.duplicated(['model','seed','selection']).any()
    predicted={}
    for r in chosen.itertuples():
        p=D/r.weight
        assert digest(p)==r.sha256
        dest=folder/f'{r.model}_{r.seed}_{r.selection}.npy'
        key=(r.model,r.seed,r.epoch,r.selection=='original_last')
        dest=predicted.setdefault(key,dest)
        if not dest.exists():
            net=diag.model_for(SimpleNamespace(path=p,model=r.model),'cpu')
            pred=forecast(net,rp.h['raw'],rp.u,'cpu')
            np.save(dest,pred)
        pred=np.load(dest)
        assert pred.shape==(len(rp.ids),101,6) and np.isfinite(pred).all()
        if r.selection=='raw':
            ident=f'{r.model}_C1_{r.seed}_n100'
            rec=archives.members().set_index('id').loc[ident]
            oldpred=np.load(archives.predictions(pop,rec.extra)/(ident+'.npy'))
            np.testing.assert_allclose(oldpred,np.load(folder/(ident+'_state_100.npy')),atol=2e-4,rtol=1e-4)
            for key,arr in [('C1',oldpred),('plus',pred)]:
                labels.append((r.model,r.seed,key));paths.append(arr)
        tab=rp.measure(pred,'raw',100,'new')
        frames.append(tab.assign(model=r.model,seed=r.seed,selection=r.selection))
        records.append(dict(model=r.model,seed=r.seed,selection=r.selection,file=dest.name,sha256=digest(dest),weight_sha256=r.sha256,epoch=r.epoch))
    pd.DataFrame(records).to_csv(res/'new_predictions.csv',index=False)
    pd.concat(frames).to_parquet(res/'new.parquet',index=False)
    projection.LOCAL=C
    _,scores,checks=projection.score(pop,archives.population(pop)[0],rp.ids,np.stack(paths,axis=2),'e20')
    dump(res/'projection.json',checks)
    keys=pd.read_parquet(folder/'e20_keys.parquet')
    coeff=np.load(folder/'e20_coeff.npy')
    amplitude=np.linalg.norm(coeff.astype(float),axis=2)
    am=abs(amplitude[:,:,1:]-amplitude[:,:,:1])
    rows=[]
    for i,(m,s,label) in enumerate(labels):
        for j,axis in enumerate(AXES):
            frame=pd.DataFrame(scores[:,j,i,:4],columns=['raw','total','slow','fixed']).groupby(rp.ids.flight).mean()
            sel=(keys.channel=='vw'[j//3]).values
            ix=keys[sel].reset_index(drop=True)
            amp=pd.DataFrame(am[sel,:,i,j%3],columns=['amp1','amp2','amp3'])
            amp=amp.groupby([ix.flight,ix.window]).mean().groupby('flight').mean()
            rows.append(frame.join(amp).reset_index().assign(model=m,seed=s,label=label,axis=axis))
    harm=pd.concat(rows)
    baseline=pd.read_parquet(old(12)/'results'/pop/'e12_flight_seed.parquet').reset_index()
    base=harm.query('label=="C1"').set_index(['flight','model','seed','axis'])
    ref=baseline.set_index(['flight','model','seed','axis']).loc[base.index]
    np.testing.assert_allclose(base[['raw','total','slow','fixed']],ref[['full','total','slow','fixed']],atol=2e-5,rtol=5e-4)
    harm.to_parquet(res/'harmonics.parquet',index=False)
if __name__=='__main__':
    if sys.argv[1]=="freeze":freeze();sys.exit()
    evaluate(sys.argv[1])
