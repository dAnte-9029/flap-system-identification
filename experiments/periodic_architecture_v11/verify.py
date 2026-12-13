"""Independent resampling by explicit indexing, and release checks."""
import subprocess
from core import *
from execute import freeze


def simultaneous(primary,flight):
    arrays=[]
    for row in primary.itertuples():
        src=flight[flight.axis==row.axis].pivot(index=['flight','seed'],columns='model',values=row.term)
        y=src[row.ref]
        if row.other!='self':
            y=y-src[row.other]
        vals=y.unstack().loc[:,SEEDS]
        np.testing.assert_allclose(vals.mean(),[row.seed17,row.seed29,row.seed43],atol=1e-13,rtol=0)
        arrays.append(vals.mean(axis=1).values)
    x=np.stack(arrays,1)
    n=len(x)
    rng=np.random.default_rng(17)
    b=x[rng.choice(n,(2000,n),replace=True)].mean(1)
    est=x.mean(0)
    sd=b.std(0,ddof=1)
    assert np.all(sd>0) and not primary.zero_sd.any()
    c=np.percentile(np.max(np.abs(b-est)/sd,1),95)
    loo=np.stack([np.delete(x,i,axis=0).mean(0) for i in range(n)])
    observed=primary[['estimate','lo','hi','sim_lo','sim_hi','same','loo_min','loo_max']].values.T
    expected=np.array([est,*np.percentile(b,[2.5,97.5],axis=0),est-c*sd,est+c*sd,
                       (x*est>0).sum(0),loo.min(0),loo.max(0)])
    np.testing.assert_allclose(observed,expected,atol=2e-13,rtol=0)
    return float(abs(observed-expected).max())


def validate(pop):
    out=RES/pop
    rec=json.loads((out/'run.json').read_text())
    assert rec['code']==freeze()
    for r in rec['members']:
        assert r['signature']==rec['signature'] and digest(HERE/r['path'])==r['sha256']
    for path,h in rec['analysis']['cache'].items():
        assert digest(HERE/path)==h
    n,w=POPS[pop]
    win=pd.read_parquet(out/'windows.parquet')
    assert len(win)==w and win.flight.nunique()==n and win.window.is_unique
    old=pd.read_parquet(out/'e9_flight_seed.parquet')
    a=pd.read_parquet(out/'e10_flight_seed.parquet')
    b=pd.read_parquet(out/'e11_flight_seed.parquet')
    p=pd.read_csv(out/'e10_effects.csv').query('primary')
    q=pd.read_csv(out/'e11_modes.csv').query('primary')
    assert len(p)==6 and len(q)==24
    assert len(b)==len(old)==90*n and len(a)==34*15*n
    assert b.set_index(KEY).index.symmetric_difference(old.index).empty
    np.testing.assert_allclose(b.A,b.S+b.feedback_sq+b.feedback_cross,atol=1e-10,rtol=0)
    np.testing.assert_allclose(b.sq_nodes,b.diagonal_nodes+b.cross_nodes,atol=1e-10,rtol=0)
    assert not b.query("model=='mlp'").memory_sq.any()
    m=a.query("input_axis=='q' and axis=='q' and period=='full'")
    np.testing.assert_allclose(a.L,a.treated-a.raw,atol=1e-12,rtol=0)
    u=a.query("period!='fixed'")
    np.testing.assert_allclose(u.K,u.treated-u[['shift-7','shift-3','shift3','shift7']].mean(1),atol=1e-12,rtol=0)
    base=a.query("period=='full'").set_index(KEY)
    err=abs(base.raw-old.A.reindex(base.index)).max()
    assert err<1e-10
    return dict(recomputed_E10=simultaneous(p,m),recomputed_E11=simultaneous(q,b),
                E10_vs_V8=err,forecast_values=15*w*101*6,
                native_points={ch:int(win['n_'+ch].sum()) for ch in 'vw'},
                maxima={k:max(r['checks'].get(k,0.) for r in rec['members'])
                        for k in set().union(*(r['checks'] for r in rec['members']))})


def release():
    import time
    start=time.monotonic()
    from PIL import Image
    results={pop:validate(pop) for pop in POPS}
    for name,n in [('components',32),('paths',48)]:
        prefix=HERE/'paper'/name
        df=pd.read_csv(prefix.with_suffix('.csv'))
        assert len(df)==n
        if name=='paths':
            np.testing.assert_allclose(df.relative,100*df.estimate/df.denominator,rtol=1e-10)
            assert (df.resolved==(df.sim_lo*df.sim_hi>0)).all()
        else:
            assert (df.lo>0).all() and (df.hi<np.where(df.axis.isin(['vN','vE']),.205,.15)).all()
        pdf=prefix.with_suffix('.pdf')
        output=subprocess.check_output(['pdfimages','-list',pdf],text=True)
        assert len(output.strip().splitlines())==2
        with Image.open(prefix.with_suffix('.png')) as im:
            im.verify()
    assert len(pd.read_csv(RES/'hypotheses.csv'))==128
    assert len(pd.read_csv(HERE/'paper/intervention_intervals.csv'))==12
    assert 'negative control denied' in (HERE/'logs/historical_holdout.log').read_text()
    for pop in POPS:
        history=pd.read_csv(RES/pop/'history.csv')
        assert len(history)==22
        for file in ['e9_directions.csv','e11_modes.csv','e9_pairs.csv']:
            z=pd.read_csv(RES/pop/file)
            assert len(z[['axis','ref','other']].drop_duplicates().query("other!='self'"))==60
        for file in ['e11_all.parquet','e10_effects.csv']:
            z=(pd.read_csv if file.endswith('csv') else pd.read_parquet)(RES/pop/file)
            assert np.isfinite(z[['estimate','lo','hi','loo_min','loo_max','seed17','seed29','seed43']]).all().all()
            assert not z[z.primary].zero_sd.any()
    status=subprocess.check_output(['git','status','--porcelain','--untracked-files=all'],cwd=ROOT,text=True)
    assert all(line[3:].startswith('experiments/periodic_architecture_v11/') for line in status.splitlines())
    subprocess.run(['git','merge-base','--is-ancestor',CFG['ancestor'],CFG['base']],check=True)
    results.update(base=CFG['base'],other_paths_changed=False,pdf_raster_images=0,
                   bootstrap_check='explicit indexed draws, 6 and 24 contrasts per population',
                   tests='logs/tests.log',elapsed_seconds=round(time.monotonic()-start,3))
    dump(RES/'verification.json',results)
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    release()
