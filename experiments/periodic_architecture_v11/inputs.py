"""Resolve exactly the two V6 caches. Never open the original sample containers."""
import os
from archive import roster
from infer import *
import archives


def resolve(pop):
    flights,manifest,info=roster(pop)
    native,official,_=archives.population(pop)
    release=V6/'results'/('development_replay' if pop=='development' else pop)
    part='validation' if pop=='development' else 'test'
    assert native.name==part
    source=native.parents[1]/'source'
    meta=pd.DataFrame(json.loads((source/'flight_provenance.json').read_text()))
    assert sorted(meta.flight_id)==flights and (meta.split==part).all()
    assert (meta.set_index('flight_id').transmission_ratio.sort_index()==
            info.set_index('flight_id').transmission_ratio.sort_index()).all()
    frozen=pd.read_csv(V9/'data_identity.csv').query('population==@pop').set_index('source')
    published=pd.read_csv(release/'source_identity.csv').set_index('file')
    assert set(frozen.index)==set(published.index) and len(frozen)==9
    hashes={}
    def check(p,expected=None):
        key=os.path.relpath(p,HERE)
        hashes[key]=digest(p)
        if expected:
            assert hashes[key]==expected,p
        return hashes[key]
    for name,r in frozen.iterrows():
        assert Path(name).name==name and name.endswith('_'+part+'.parquet')
        assert published.loc[name,'registered_parent_sha256']==manifest['artifact_sha256'][name]
        assert published.loc[name,'projection_sha256']==r.sha256
        path=source/name
        assert path.resolve().parent==source.resolve()
        check(path,r.sha256)
        fl=pd.read_parquet(path,columns=['flight_id']).flight_id
        assert len(fl)==r.rows and sorted(fl.unique())==flights
    ids=pd.read_parquet(native/'windows.parquet')
    assert len(ids)==POPS[pop][1] and ids.window.is_unique and sorted(ids.flight.unique())==flights
    for path in [official/'windows.parquet',release/'windows.parquet' if part=='test' else
                 V6.parent/'periodic_architecture_v5/results/validation/windows.parquet']:
        pd.testing.assert_frame_equal(ids,pd.read_parquet(path))
    cols=['window_id','flight_id','decision_us','segment_id','start_sample','origin_sample','end_sample']
    keys=pd.read_parquet(source/f'windows_{part}.parquet',columns=cols)
    link=ids.merge(keys.rename(columns={'flight_id':'flight','window_id':'window'}),
                   on=['flight','window','decision_us'],how='left',validate='one_to_one')
    assert not link.isna().any().any() and link.groupby('trace').flight.nunique().max()==1
    assert link.groupby('trace').segment_id.nunique().max()==1
    assert (link.start_sample<link.origin_sample).all() and (link.origin_sample<link.end_sample).all()
    for name in ['windows.parquet','hRAW.npy','hAVG.npy','u.npy',*(t+'.npz' for t in ids.trace.unique())]:
        check(native/name)
    members=archives.members().query("arm=='C1' and train_steps==100").copy()
    assert sorted(zip(members.model,members.seed))==sorted(itertools.product(MODELS,SEEDS))
    pred=pd.concat([pd.read_csv(p/'predictions.csv') for p in
                    [release,V7/'results'/pop/'supplement']]).set_index('id',verify_integrity=True)
    identity=pd.read_csv(V9/'identity.csv').set_index('id',verify_integrity=True)
    models={}
    for r in members.itertuples():
        rec=identity.loc[r.id]
        assert r.id==f'{r.model}_C1_{r.seed}_n100'
        from study import HISTORY,TARGET
        assert HISTORY[r.arm]==TARGET[r.arm]=='RAW'
        if not r.extra:
            assert r.history==r.initial==r.target=='RAW'
        assert rec.sha256==r.sha256==pred.loc[r.id,'weight_sha256']
        check(r.path,r.sha256)
        state=torch.load(r.path,weights_only=True,map_location='cpu')['state']
        ref=identity.loc[f'{r.model}_C1_{r.seed}_n25'] if r.extra else rec
        assert rec.verified_norm_id==ref.norm_sha256
        for k in ('mean','scale'):
            np.testing.assert_array_equal(state[k],json.loads(ref[k]))
        file=archives.predictions(pop,r.extra)/(r.id+'.npy')
        check(file,pred.loc[r.id,'prediction_sha256'])
        assert np.load(file,mmap_mode='r').shape==(len(ids),101,6)
        models[r.id]=(r,file)
    can=yaml.safe_load((ROOT/'configs/data/canonical_dataset_registry.yaml').read_text())
    canonical=can['datasets'][can['default_dataset_id']]
    check(ROOT/canonical['manifest_path'],canonical['manifest_sha256'])
    assert canonical['phase_contract']['column']=='mechanical_phase_rad'
    assert canonical['frequency_contract']['column']=='flap_frequency_hz'
    for p in [V9/'identity.csv',V9/'data_identity.csv',V9/'e7'/pop/'screen.parquet',
              RES/pop/'archive.json',RES/pop/'e9_flight_seed.parquet',
              ROOT/'dataset'/CFG['dataset']/'dataset_manifest.json',ROOT/'dataset'/CFG['dataset']/'flight_provenance.json']:
        check(p)
    provenance=dict(dataset=CFG['dataset'],population=pop,partition=part,scoped_only=True,
                    parent_hashes_from_manifest=published.registered_parent_sha256.to_dict(),
                    canonical_metadata_only=canonical,phase=manifest['config']['phase'],
                    native_ratios=info.transmission_ratio.unique().tolist(),
                    normalization=identity.loc[list(models)].verified_norm_id.to_dict(),files=hashes)
    return native,link,models,provenance


def tapes(pop,smoke):
    native,link,models,provenance=resolve(pop)
    ids,raw,avg,u,_,truth=diag.tapes(pop)
    pd.testing.assert_frame_equal(ids,link[ids.columns])
    assert np.array_equal(raw[:,:,6:],avg[:,:,6:])
    assert np.array_equal(raw[:,-1,:6],truth['raw'][:,0])
    assert all(np.isfinite(x).all() for x in [raw,avg,u,truth['raw']])
    if smoke:
        link=link.iloc[:CFG["batch"]].copy()
    n=len(link)
    clocks=[[],[]]
    for trace,g in link.groupby('trace',sort=False):
        with np.load(native/(trace+'.npz')) as z:
            data=dict(z)
        for j,ch in enumerate('vw'):
            t,pub=data['t'+ch],data['pub'+ch]
            assert np.all(np.diff(t)>0) and np.all(np.diff(pub)>=0)
            for r in g.itertuples():
                i=r.Index
                dec=r.decision_us*1e-6
                th=dec+np.arange(-20,1)*.02
                ix=pub.searchsorted(th+1e-12,'right')-1
                assert ix.min()>=0 and max(th-t[ix])<=.05
                sl,k,a=nodes(t,dec)
                assert ix[-1]==sl.start-1 and data['good'+ch][ix[0]:sl.stop].all()
                for h,key in [(raw,'raw'),(avg,'avg')]:
                    np.testing.assert_array_equal(h[i,:,j*3:j*3+3],data[key+ch][ix].astype('f'))
                assert len(clocks[j])==i
                clocks[j].append((k,a,t[sl]-dec,data['raw'+ch][sl].astype(float)))
    for j,ch in enumerate('vw'):
        link['n_'+ch]=[len(x[0]) for x in clocks[j]]
    return native,link,models,provenance,(raw[:n],avg[:n],u[:n],truth['raw'][:n],clocks)
