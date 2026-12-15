from stats import *

sel=pd.read_csv(R/'selection.csv')
assert len(sel)==60 and sel.selected.sum()==12
assert sel.query('rank==1').variant.to_list()==['T27','F27']
pd.testing.assert_frame_equal(sel.fillna(''),select(pd.read_csv(R/'round4_ranking.csv')))
records=[]
members=[]
for g in ['reuse','fixed','round1','round2','round3','round4','confirm']:
    meta=pd.read_csv(R/f'{g}.csv')
    ids=set(jobs(g))
    assert len(meta)==len(ids) and ids==set(zip(meta.network,meta.variant,meta.seed))
    np.testing.assert_allclose(meta.loss,meta.replay,atol=2e-5,rtol=.0005)
    assert (meta.updates==5904).all() and meta.new.eq(g!='reuse').all()
    df=pd.read_parquet(R/f'{g}.parquet')
    assert len(df)==len(meta)*27*6 and np.isfinite(df[['slow','fixed','full']]).all().all()
    members.append(meta)
    records.append(dict(group=g,members=len(meta),new_updates=meta[meta.new].updates.sum(),
                     gpu_hours=meta[meta.new].seconds.sum()/3600,base=','.join(meta.base.unique())))
d=pd.concat(members)
assert not d.duplicated(['network','variant','seed']).any()
assert d.new.sum()==138 and d[d.new].updates.sum()==814752
p=pd.DataFrame(records)
p.to_csv(R/'budget.csv',index=False)
print(p.to_string(index=False),p.gpu_hours.sum(),(d.loss-d.replay).abs().max())
dev=pd.read_csv(R/'development_metrics.csv')
hist=pd.read_csv(R/f'{HIST}_metrics.csv')
x=pd.read_parquet(R/f'{HIST}.parquet')
idx=['network','variant','seed']
expect=set(jobs('fixed')+jobs('reuse')+jobs('confirm')+[(r.network,r.variant,17) for r in sel[sel.selected].itertuples()])
assert set(x[idx].itertuples(index=False,name=None))==expect and len(x)==111*28*6
assert x.flight.nunique()==28 and not set(x.flight)&set(df.flight)
assert not x.duplicated(idx+['flight','axis']).any()
for y in [dev,hist]:
    assert np.isfinite(y.select_dtypes('number')).all().all()
    for m,v in [(T,'T27'),(F,'F27')]:
        a=y[(y.network==m)&(y.reference==OLD[m])].set_index(['variant','seed'])
        for name in [v,OLD[m]]:
            np.testing.assert_allclose(a.loc[(name,'avg'),C+['S']].to_numpy(float),
                                       a.loc[name].loc[['17','29','43'],C+['S']].mean().to_numpy(float))
        r=a.loc[v]
        dval=dev[(dev.network==m)&(dev.reference==OLD[m])&(dev.variant==v)].set_index("seed")
        for k in 'APG':
            if y is hist:
                test=pd.read_csv(R/'primary_tests.csv').set_index('test').loc[v+'_'+k]
                np.testing.assert_allclose(test.estimate,r.loc['avg',k])
                assert test.criterion==bool(test.hi<0 and (dval.loc[["29","43"],k]<0).all())
                print(v,k,'pass',bool(test.hi<0 and (dval.loc[['29','43'],k]<0).all()))
# Verify all saved rankings on their own eligible sets.
for i in range(1,5):
    a=pd.read_csv(R/f'round{i}_ranking.csv',dtype={'seed':str})
    ids=set(a.variant)
    b=rank(dev[dev.variant.isin(ids)])
    pd.testing.assert_frame_equal(a,b.assign(params=b.params.map(str)),check_dtype=False)
