"""Exploratory ratio intervals and harmonic component checks for the E12 archives."""
from setup12 import *
from paired import weights,linear


def details(pop):
    out=RES/pop
    e=pd.read_parquet(out/'e12_flight_seed.parquet')
    e9=pd.read_csv(out/'e9.csv')
    c=pd.read_parquet(out/'e12_harmonics_flight.parquet')
    features=[k for k in c.columns if k not in ('member','flight','axis','order')]
    c['network']=c.member.str.split('_').str[0]
    c['seed']=c.member.str.split('_').str[2].astype(int)
    c=c.set_index(['network','axis','order','flight','seed']).sort_index()
    w,fl,days=weights(pop)
    boot=w[-10000:]
    ratios=[];rows=[]
    for m,a in itertools.product(R,AXES):
        def take(net):return e.xs((net,a),level=('model','axis'))[METRICS].groupby(level='flight').mean()
        delta=take('mlp')-take(m)
        assert delta.index.tolist()==fl
        draws=boot@delta.values
        resolved=np.prod(np.quantile(draws[:,0],[.025,.975]))>0
        for i,term in enumerate(METRICS[1:],1):
            q=e9[(e9.axis==a)&(e9.term==term)&(((e9.ref==m)&(e9.other=='mlp'))|((e9.ref=='mlp')&(e9.other==m)))]
            assert len(q)==1
            if resolved:
                estimate=delta[term].mean()/delta.total.mean()
                strict(estimate,q.signed_fraction.item())
                lo,hi=np.quantile(draws[:,i]/draws[:,0],[.025,.975])
            else:estimate=lo=hi=np.nan
            ratios.append((m,a,term,estimate,lo,hi))
        for order in [1,2,3]:
            dif=c.loc['mlp',a,order][features]-c.loc[m,a,order][features]
            for k in features:
                rows.append((dict(network=m,axis=a,order=order,metric=k),dif[k].unstack().loc[fl,SEEDS].values))
    linear(pop,rows).to_csv(out/'harmonic_differences.csv',index=False)
    pd.DataFrame(ratios,columns=['network','axis','term','fraction','lo','hi']).to_csv(out/'e9_fraction.csv',index=False)
