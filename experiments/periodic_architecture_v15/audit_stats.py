"""Reconstruct every simultaneous family using repeated flight IDs instead of weights."""
from common15 import *
def check(pop):
    out=O/pop
    data=pd.read_parquet(out/'flight_seed.parquet')
    table=pd.read_csv(out/'primary.csv').set_index(['family','effect','axis'],verify_integrity=True)
    obs={}
    for stage in ['E23','E24']:
        d=data[data.stage==stage]
        ids=sorted(d.flight.unique());n=len(ids)
        counts=np.random.default_rng(17).multinomial(n,[1/n]*n,size=2000)
        sample=np.stack([np.repeat(np.arange(n),c) for c in counts])
        def values(model,key,metric='J'):
            frame=d[(d.model==model)&(d.condition==key)&(d.metric==metric)]
            x=np.stack([frame[frame.seed==s].set_index('flight',verify_integrity=True).loc[ids,['p','q']].values for s in SEEDS])
            return np.vstack([x.mean(1),x.mean(0)[sample].mean(1)])
        def gap(key):return values('transformer',key)-values('tcn',key)
        def gain(key):return values('transformer','A')-values('transformer',key)
        if stage=='E23':
            for k in 'BC':
                obs['main','Transformer_U_'+k]=gain('input_'+k)
                obs['main','X_'+k]=gap('A')-gap('input_'+k)
                obs['route','input_minus_base_'+k]=gap('base_'+k)-gap('input_'+k)
                obs['route','both_X_'+k]=gap('A')-gap('both_'+k)
            obs['main','L']=gap('input_B')-gap('input_C')
            def response(m):
                return sum(values(m,k,'avg_shift_sq') for k in ['input_C','self_plus','other_minus','other_plus'])/4
            obs['response','R_difference']=response('transformer')-response('tcn')
        else:
            obs['harmonic','Transformer_reconstruction']=values('transformer','C','power')-values('transformer','N','power')
            obs['harmonic','Transformer_U_H']=gain('input_H')
            obs['harmonic','X_H']=gap('A')-gap('input_H')
            obs['harmonic','X_H_minus_N']=gap('input_N')-gap('input_H')
    errors={}
    for fam,names in cfg['families'].items():
        vals=np.column_stack([obs[fam,k] for k in names])
        point=vals[:3].mean(0);draws=vals[3:]
        sd=np.std(draws,0,ddof=1)
        assert sd.min()>0
        c=np.percentile((abs(draws-point)/sd).max(1),95)
        expected=np.column_stack([point,np.percentile(draws,[2.5,97.5],axis=0).T,vals[:3].T,point-c*sd,point+c*sd])
        sub=table.loc[[(fam,k,a) for k in names for a in ('p','q')]]
        errors[fam]=strict(sub[['estimate','lo','hi','seed17','seed29','seed43','sim_lo','sim_hi']],expected)
        stable=(np.sign(vals[:3])==np.sign(point)).all(0)&(abs(point)>c*sd)
        assert np.array_equal(sub.verdict!='unresolved',stable)
    dump(out/'paired_check.json',errors)
    print(pop,errors)
if __name__=='__main__':
    for pop in sys.argv[1:] or POPS:check(pop)
