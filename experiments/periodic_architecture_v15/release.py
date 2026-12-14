import subprocess
from run import freeze
from replay import *
freeze()
hyp=pd.read_csv(O/'hypotheses.csv')
assert len(hyp)==56 and not hyp.duplicated(['population','family','effect','axis']).any()
result=dict(plan=cfg['plan'],baseline=cfg['baseline'],code=sources(),members=6,training=0,sealed_access=False,populations={})
for pop,(n,nw) in POPS.items():
    out=O/pop
    def read(k):return json.loads((out/(k+'.json')).read_text())
    native=read('native_check');checks=read('paired_check');execution=read('execution')
    assert max(native['maxima'].values())<1e-10 and max(checks.values())<1e-10
    assert native['mask_match'] and native['sentinel']
    bound=read('inputs')['binding']
    for k,v in bound['code'].items():assert result['code'][k]==v
    records=pd.read_csv(out/'cache.csv')
    assert len(records)==108 and not records.duplicated(['model','seed','condition']).any()
    assert set(records.binding)=={Cache(pop,bound).token}
    screen=pd.read_parquet(out/'cycles.parquet')
    n24=int(screen.cycles.ne('').sum())
    assert len(screen)==nw and screen.window.is_unique and screen.flight.nunique()==n
    assert np.array_equal(records.windows,np.where(records.condition.isin(cfg['E24']),n24,nw))
    frame=pd.read_parquet(out/'flight_seed.parquet')
    assert not frame.duplicated(['stage','condition','metric','flight','seed','model']).any()
    fx=pd.read_parquet(out/'effects.parquet')
    assert np.isfinite(fx[['estimate','lo','hi','seed17','seed29','seed43']]).all().all()
    assert np.isfinite(frame.loc[frame.norm.isna(),AXES]).all().all()
    assert np.isfinite(frame.loc[frame.norm.notna(),'norm']).all()
    summary=fx[fx.family.notna()].groupby(['family','verdict']).size().unstack(fill_value=0)
    with np.load(out/'clock.npz') as z:
        stamps=z['stamps']
        assert stamps.shape==(nw,101,2,5) and np.isfinite(stamps).all()
        ranges={k:[float(stamps[:,:,:,i].min()),float(stamps[:,:,:,i].max())] for i,k in enumerate(['period','lag'])}
    # Publish requested node timing records. Preserve exact floating periods;
    # the four timestamp differences come from integer microsecond clocks.
    us=np.rint(stamps[:,:,:,1:]*1e6).astype('int32')
    strict(us*1e-6,stamps[:,:,:,1:])
    times=pd.DataFrame(us.reshape(-1,4),columns=['lag_us','truth_right_us','encoder_us','encoder_available_us'])
    times['period_s']=stamps[:,:,:,0].ravel()
    times.to_parquet(out/'node_clock.parquet',compression='zstd',compression_level=9,index=False)
    raw=out/'clock.npz';dest=C/pop/'clock.npz'
    if not raw.is_symlink():
        alias=out/'clock.link'
        alias.symlink_to(os.path.relpath(dest,out))
        raw.replace(dest)
        alias.replace(raw)
    assert raw.resolve()==dest
    means=pd.read_parquet(V/pop/'auto.parquet').query('steps==100 and scope=="full" and end==100 and path in ["C1_avg","C2"] and model in @models')
    means.groupby(['model','path','seed'])[AXES].mean().to_csv(out/'v14_reference.csv')
    result['populations'][pop]=dict(windows=nw,flights=n,e24_windows=n24,conditions=len(records),
      member_window_conditions=int(records.windows.sum()),missing_members=[],nonfinite=0,duplicate_keys=0,
      clocks=ranges,intervention=execution,independent=native,statistics=checks,verdicts=summary.to_dict('index'),
      coverage=pd.read_csv(out/'coverage.csv').to_json(orient='records'))
    result['populations'][pop]['coverage']=json.loads(result['populations'][pop]['coverage'])
for stage in ['E22','E23','E24']:
    p=D/'paper'/stage
    for ext in ['.csv','.pdf','.png']:assert p.with_suffix(ext).stat().st_size>0
    assert len(subprocess.check_output(['pdfimages','-list',p.with_suffix('.pdf')],text=True).splitlines())==2
result['verified']=True
dump(O/'verification.json',result)
print('PASS')
