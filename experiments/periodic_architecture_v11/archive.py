"""E9, using only published results and registry metadata."""
from core import *


def roster(pop):
    reg=yaml.safe_load((ROOT/'configs/data/velocity_rate_dataset_registry.yaml').read_text())
    assert reg['default_dataset_id']==CFG['dataset']
    record=reg['datasets'][CFG['dataset']]
    manifest=ROOT/record['manifest_path']
    assert digest(manifest)==record['manifest_sha256']
    obj=json.loads(manifest.read_text())
    prov=manifest.parent/'flight_provenance.json'
    assert digest(prov)==obj['artifact_sha256'][prov.name]
    part='validation' if pop=='development' else 'test'
    info=pd.DataFrame(json.loads(prov.read_text())).query("split==@part and sampling_group=='main_50hz'")
    assert len(info)==POPS[pop][0] and info.flight_id.is_unique
    if part=='test':
        path=V6/'historical_roster.csv'
        assert digest(path)==CFG['historical_roster_sha256']
        fixed=pd.read_csv(path)
        audited=pd.read_csv(V6.parent/'periodic_architecture_v5/results/audit_flights.csv')
        for source in [info,audited.query('historic_performance and six_axis_candidate')]:
            pd.testing.assert_frame_equal(fixed,source[fixed.columns].sort_values('flight_id').reset_index(drop=True))
        assert fixed.flight_date.value_counts().to_dict()=={'2026-09-08':6,'2026-09-19':22}
    return sorted(info.flight_id),obj,info


def e9(pop):
    out=RES/pop
    out.mkdir(exist_ok=True,parents=True)
    flights,_,_=roster(pop)
    keys=list(itertools.product(flights,SEEDS,MODELS,AXES))
    files={}
    def read(path):
        files[str(path.relative_to(ROOT))]=digest(path)
        return pd.read_csv(path) if path.suffix=='.csv' else pd.read_parquet(path)
    win=read(V8/f'{pop}_windows.parquet')
    assert win.window.nunique()==POPS[pop][1] and set(win.flight)==set(flights)
    aligned(win,['window','axis'],itertools.product(win.window.unique(),AXES))
    e=V9/'e7'/pop
    screen=read(e/'screen.parquet').query('max_order>=3 and window_has_two_order3')
    support=[]
    for ch,g in screen.groupby('channel'):
        assert not g.duplicated(['flight','trace','window','cycle']).any()
        assert set(zip(g.flight,g.window))==set(zip(win.flight,win.window))
        support.append(dict(channel=ch,flights=len(flights),full_windows=win.window.nunique(),
                            beat_windows=g.window.nunique(),beats=len(g),samples=g.samples.sum(),
                            distinct=len(g.drop_duplicates(['flight','trace','cycle']))))
    pd.DataFrame(support).to_csv(out/'support.csv',index=False)
    raw=read(V8/f'{pop}_components.parquet').query('start==0 and end==2')
    base=aligned(raw,KEY,keys)[['total']].rename(columns={'total':'A'})
    native=[]
    for model,seed in itertools.product(MODELS,SEEDS):
        z=read(V8/'native'/pop/f'{model}_C1_{seed}_n100.parquet')
        z=z.query("readout=='native' and end==100").melt(['flight','mode'],AXES,var_name='axis')
        native.append(z.assign(model=model,seed=seed))
    nat=aligned(pd.concat(native),KEY+['mode'],itertools.product(flights,SEEDS,MODELS,AXES,['autonomous','local']))
    nat=nat.value.unstack().reindex(base.index)
    err=abs(base.A-nat.autonomous).max()
    np.testing.assert_allclose(base.A,nat.autonomous,atol=TOL['native'][0],rtol=TOL['native'][1])
    base['L']=nat.local
    comp=aligned(read(e/'flight_seed_components.parquet').query("variant=='primary'"),KEY,keys).drop(columns='variant')
    assert len(comp.columns)==16
    table=base.join(comp)
    table.to_parquet(out/'e9_flight_seed.parquet')
    ranks=read(V7/'paper/rankings.csv').query("population==@pop and path=='C1_raw' and training==2 and prediction==2 and metric in @AXES")
    rms=base.A.groupby(['axis','model','seed']).mean().pow(.5).groupby(['axis','model']).mean()
    ref=aligned(ranks.rename(columns={'metric':'axis'}),['axis','model'],rms.index)
    rankerr=abs(rms-ref.rmse).max()
    np.testing.assert_allclose(rms,ref.rmse,atol=1e-10,rtol=0)
    means=base.groupby(['axis','model']).mean().assign(table_III=rms)
    means.join(means.groupby('axis').rank().add_suffix('_rank')).to_csv(out/'e9_ranks.csv')
    checks=Tests()
    closure=abs(comp.total-comp.drop(columns='total').sum(1)).max()
    for axis in AXES:
        c=CFG['E9'].get(axis)
        for refmod,other in pairs(axis):
            delta=table.xs((refmod,axis),level=['model','axis'])-table.xs((other,axis),level=['model','axis'])
            closure=max(closure,abs(delta.total-delta[comp.columns.drop('total')].sum(1)).max())
            if c:
                delta['above_half']=delta[c]-.5*delta.total
            if axis=='vD':
                delta['fixed_minus_slow']=delta.fixed-delta.slow
            for term,y in delta.items():
                checks.add(y.unstack().loc[flights,SEEDS].values,axis=axis,ref=refmod,other=other,term=term)
    assert closure<=TOL['identity']
    df=checks.table()
    totals=df.query("term=='total'").set_index(['axis','ref','other'])
    for i,row in df.iterrows():
        d=totals.loc[row.axis,row.ref,row.other]
        if row.term in comp.columns and (d.lo>0 or d.hi<0):
            df.loc[i,'signed_fraction']=row.estimate/d.estimate
    df.to_csv(out/'e9_pairs.csv',index=False)
    wide=df.query("term in ['L','A','total','above_half','fixed_minus_slow']").pivot(
        index=['axis','ref','other'],columns='term',values=['estimate','lo','hi'])
    wide.columns=['_'.join(col) for col in wide.columns]
    wide['reversal']=wide.estimate_A*wide.estimate_L<0
    wide['resolved_reversal']=(wide.lo_A>0)&(wide.hi_L<0)|(wide.hi_A<0)&(wide.lo_L>0)
    wide['majority']=(wide.lo_total>0)&(wide.lo_above_half>0)
    wide.to_csv(out/'e9_directions.csv')
    stats=dict(closure=closure,v7_rmse=rankerr,v8_native=err,rows=len(table))
    print(pop,stats,flush=True)
    dump(out/'archive.json',dict(inputs=files,checks=stats))
