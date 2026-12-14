"""Independently reconstruct the primary family from V15 source rows."""
from e25 import *


def synthetic():
    err = np.array([1.,-1.])
    cases = dict(zero=([0,0],0,0,0),amplify=(err,1,2,3),improve=(-err,1,-2,-1),
                 overshoot=(-3*err,9,-6,3),orthogonal=([1,1],1,0,1))
    for d,p,k,change in cases.values():
        np.testing.assert_equal([np.mean(np.square(d)),2*err.dot(d)/2,
                                 np.mean((err+d)**2-err**2)],[p,k,change])
    for u,expected in [(np.zeros(2),0.),(2*err,8.)]:
        i,b = err,-err
        r = u-(i+b)
        loss = lambda x: np.mean((err+x)**2-err**2)
        T = 2*np.mean(i*b)
        I = np.mean(2*(err+i+b)*r+r*r)
        assert T==-2 and I==expected and loss(u)-loss(i)-loss(b)==T+I
    return list(cases)+['cancellation','nonlinear']


def independently(pop,main):
    source = pd.read_parquet(V/'results'/pop/'flight_seed.parquet')
    flights = sorted(source.flight.unique())
    n = len(flights)
    counts = np.random.default_rng(17).multinomial(n,[1/n]*n,2000)
    indices = np.array([np.repeat(np.arange(n),c) for c in counts])
    raw = {}
    for model in ['transformer','tcn']:
        def values(key,metric):
            df = source[(source.stage=='E23')&(source.model==model)&
                        (source.condition==key)&(source.metric==metric)]
            return np.stack([df[df.seed==s].set_index('flight',verify_integrity=True).loc[
                flights,['p','q']].values for s in [17,29,43]])
        dz = values('input_C','J')-values('A','J')
        p = values('input_C','avg_shift_sq')
        raw[model,'Delta'],raw[model,'P'],raw[model,'K'] = dz,p,dz-p
    for k in ['Delta','K','P']:
        raw['diff',k] = raw['transformer',k]-raw['tcn',k]
    fields = [(m,k) for m,k in raw if k!='P' or m=='diff']
    vals = np.concatenate([raw[item] for item in fields],axis=2)
    seed = vals.mean(axis=1)
    center = seed.mean(axis=0)
    draws = vals.mean(axis=0)[indices].mean(axis=1)
    sigma = draws.std(axis=0,ddof=1)
    assert (sigma>0).all()
    half = np.percentile(np.max(abs(draws-center)/sigma,axis=1),95)*sigma
    expected = np.vstack([seed,center,np.percentile(draws,[2.5,97.5],axis=0),center-half,center+half])
    ref = main.set_index(['model','metric','axis'],verify_integrity=True).loc[
        [(m,k,a) for m,k in fields for a in ('p','q')]]
    log = {}
    for col,row in zip(['seed17','seed29','seed43','estimate','lo','hi','sim_lo','sim_hi'],expected):
        compare(log,col,ref[col],row)
    stable = (np.sign(seed)==np.sign(center)).all(0)&(abs(center)>half)
    assert np.array_equal(ref.verdict,np.where(stable,np.where(center>0,'positive','negative'),'unresolved'))
    return log


for name,h in json.loads((O/'locked.json').read_text()).items():
    assert digest(D/name)==h
hyp = pd.read_csv(O/'hypotheses.csv',float_precision='round_trip')
assert len(hyp)==92 and not hyp.duplicated(['population','model','axis','contrast','metric']).any()
assert not hyp.zero_sd.any() and np.isfinite(hyp.select_dtypes('number')).all().all()
report = dict(status='PASS',synthetic=synthetic(),training=0,forward=0,new_conditions=0,
              restored=0,reused=0,missing=[],populations={})
for pop in pops:
    main = hyp[hyp.population==pop]
    assert main.family.value_counts().to_dict()==dict(main=14,path=16,sign=8,harmonic=8)
    index = json.loads((O/pop/'index.json').read_text())
    report['reused'] += index['reused']
    report['populations'][pop] = dict(native=json.loads((O/pop/'native.json').read_text()),
        table=json.loads((O/pop/'table_checks.json').read_text()),
        independent=independently(pop,main[main.family=='main']),coverage=pops[pop])
dump(O/'verification.json',report)
print('PASS',report['reused'])
