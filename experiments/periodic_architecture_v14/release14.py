"""Small release checks; never read original sample containers."""
from base14 import *
def read(f):return json.loads(f.read_text())
cfg=yaml.safe_load((D/'research.yaml').read_text())
assert cfg['tolerance']==TOL
assert cfg['plan']==subprocess.check_output(['git','log','-1','--format=%H','--','PLAN.md'],cwd=D,text=True).strip()
assert len(weights())==135
expected=np.array([[.8597,.7966,.7591,.2711,.2381,.2360],[.9216,.7715,.7609,.2318,.2046,.2084],
                   [.9036,.8318,.8147,.2345,.2273,.2280],[.7891,.7246,.7241,.1914,.1771,.1774],
                   [.7842,.7012,.6852,.2204,.1785,.1783]])
table=pd.read_csv(O/'development_table.csv').set_index(['model','path']).sort_index()
matrix=table[['velocity','rate']].unstack().loc[['mlp','gru','lstm','tcn','transformer'],pd.MultiIndex.from_product([['velocity','rate'],['C1_avg','C2','C3']])]
np.testing.assert_array_equal(matrix.values.round(4),expected)
result=dict(plan=cfg['plan'],code_sha256={str(p.relative_to(D)):digest(p) for p in [*D.glob('*.py'),D/'paper/plot.py',D/'research.yaml']},
            table_v_matching_cells=30,archived_models=135,training={},loss=read(O/'loss_test.json'),populations={})
for m,s in itertools.product(nets,SEEDS):
    folder=O/f'{m}_{s}'
    df=pd.read_csv(folder/'curve.csv')
    conf=read(folder/'config.json')
    assert np.array_equal(df.updates,np.arange(1,145)*41)
    strict(df.lr,[study.rate(i) for i in range(1,145)])
    assert read(folder/'first.json')['delta']>0 and df.norm.min()>0
    result['training'][folder.name]=dict(seconds=df.seconds.iloc[-1],updates=int(df.updates.iloc[-1]),epochs=read(folder/'done.json'),
            max_graph_error=max(x[-1] for x in conf['grad_raw_avg_graph_error']))
v=pd.read_csv(O/'validation_check.csv')
assert len(v)==30 and not v.duplicated(['model','seed','label']).any()
result['validation_delta']=float(v.raw_diff.max())
for pop,(n,nw) in POPS.items():
    path=O/pop
    rec=pd.read_csv(path/'replay.csv')
    other=pd.read_csv(path/'new_predictions.csv')
    assert len(rec)==rec.file.nunique()==276 and len(other)==24
    assert rec.node_error.count()==240 and rec.native_error.count()==96
    data=pd.read_parquet(path/'reset.parquet')
    coverage=pd.read_csv(path/'coverage.csv')
    assert coverage.query('k>=50').windows.eq(nw).all() and coverage.query('k<25').inside.eq(0).all()
    assert coverage.query('k==25').windows.between(1,nw).all()
    assert data.query('scope=="inside"').groupby(['model','path','seed','mode','k']).flight.nunique().eq(n).all()
    assert not data[AXES].isna().any().any()
    fx=pd.read_parquet(path/'effects.parquet')
    assert fx.family.value_counts().to_dict()==cfg['families']
    assert np.isfinite(fx[['value','lo','hi']].values).all()
    assert fx.n.eq(n).all()
    stats=read(path/'statistics_check.json')
    assert set(stats)==set(cfg['families']) and max(stats.values())<=1e-10
    checks=read(path/'projection.json')
    assert max(checks['orthogonal'],checks['closure'])<1e-10
    auto=pd.read_parquet(path/'auto.parquet')
    a=data.query('k==100 and scope=="full"')
    keys=['model','seed','path','steps','flight','end']
    x=a.set_index(keys,verify_integrity=True)
    error=strict(x[AXES],auto.query('scope=="full"').set_index(keys,verify_integrity=True).loc[x.index,AXES])
    hold=read(O/(pop+'_sources.json'))
    assert hold['scoped_only'] and hold['dataset']==cfg['dataset']
    result['populations'][pop]=dict(flights=n,windows=nw,distinct_replay_weights=96,reset_runs=len(rec),selection_runs=other.file.nunique(),
         node_max=rec.node_error.max(),native_max=rec.native_error.max(),archived_autonomous_difference=error,
         harmonic_check=read(path/'harmonic_check.json'),native_sample=read(path/'native_check.json'),independent_interval_max=stats,projection=checks,
         stable=fx[fx.stable.eq(True)].family.value_counts().to_dict(),unavailable_inside_steps=[1,5,10],inside25_windows_vw=coverage.query('k==25').windows.tolist())
for name in ['history','reset','tradeoff']:
    p=D/'paper'/name
    for ext in ['.png','.pdf','.csv']:assert p.with_suffix(ext).stat().st_size>0
    assert len(subprocess.check_output(['pdfimages','-list',p.with_suffix('.pdf')],text=True).splitlines())==2
result.update(verified=True,missing_members=[],sealed_access=False,vector_pdfs=3)
dump(O/'verification.json',result)
print('PASS',result['populations'])
