"""Factor contrasts, simple effects, and residual MLP gaps on matched support."""
from setup12 import *
from paired import weights,linear,conditions
from coefficients import summarize,NAMES
from e12 import window_tables

HARM=[*NAMES,'complex_mse','amplitude_sq','phase_weighted']
ALL=['full',*METRICS]
DIRECT=['FU-RU','RC-RU']


def effects(mlp,ru,fu,rc,fc):
    history=fu-ru
    memory=rc-ru
    hc=fc-rc
    mf=fc-fu
    interaction=hc-history
    strict(interaction,mf-memory)
    h=(history+hc)/2
    m=(memory+mf)/2
    residual=mlp-fc
    strict(mlp-ru,residual+h+m)
    return {'FU-RU':history,'FC-RC':hc,'RC-RU':memory,'FC-FU':mf,'interaction':interaction,
            'MLP-RU':mlp-ru,'MLP-FC':residual,'FC-RU':fc-ru,'mean_encoding':h,'mean_memory':m}


def row_id(net,v,s):
    return f'mlp_MLP_{s}' if v=='MLP' else f'{net}_{v}_{s}'


def summarize_matrix(pop):
    out=RES/pop
    table=pd.read_csv(RES/'models.csv')
    ids=pd.read_parquet(out/'windows.parquet')
    matrix=np.load(LOCAL/pop/'matrix_scores.npy',mmap_mode='r')
    assert matrix.shape==(len(ids),6,27,17)
    assert pd.read_csv(out/'predictions.csv').member.tolist()==table.member.tolist()
    x,_=window_tables(pop)
    arrays=matrix.reshape(len(ids),-1)
    average=pd.DataFrame(arrays).groupby(ids.flight).mean()
    fl=weights(pop)[1]
    assert average.index.tolist()==fl
    idx=pd.MultiIndex.from_product([fl,AXES,table.member],names=['flight','axis','member'])
    flight=pd.DataFrame(average.values.reshape(-1,17),index=idx,columns=ALL)
    flight=flight.reset_index().merge(table[['member','network','variant','seed']],on='member',validate='many_to_one')
    flight.to_parquet(out/'e14_flight_seed.parquet',index=False)
    closure=strict(flight.total,flight[TERMS+CROSS].sum(axis=1))
    k=['network','variant','axis']
    seed=flight.groupby(k+['seed'])[ALL].mean()
    seed['rmse']=np.sqrt(seed.full)
    seed.to_csv(out/'scores_seed.csv')
    summary=seed.groupby(k).mean()
    summary[['rmse',*ALL]].to_csv(out/'scores.csv')
    harms,worst=summarize(pop,'matrix',table.member.values)
    harms=harms.merge(table[['member','network','variant','seed']],on='member',validate='many_to_one')
    harms.groupby(k+['order'])[HARM].mean().to_csv(out/'harmonics_matrix.csv')
    comp=flight.set_index(['axis','member','flight'])[ALL].sort_index()
    coef=harms.pivot(index=['axis','member','flight'],columns='order',values=HARM).sort_index()
    coef.columns=[f'B{order}_{metric}' for metric,order in coef.columns]
    assert comp.index.equals(coef.index)
    combined=comp.join(coef)
    assert combined.notna().all().all()
    rows=[]
    for net,axis in itertools.product(R,AXES):
        def values(v):
            mat=[combined.loc[axis,row_id(net,v,s)].loc[fl].values for s in SEEDS]
            return np.stack(mat,axis=1)
        contrasts=effects(*(values(v) for v in ['MLP','RU','FU','RC','FC']))
        for effect,arr in contrasts.items():
            for j,metric in enumerate(combined.columns):
                family=''
                if metric==CFG['primary'].get(axis):
                    if effect in DIRECT:family='direct'
                    elif effect=='interaction':family='interaction'
                rows.append((dict(network=net,axis=axis,metric=metric,contrast=effect,family=family),arr[:,:,j]))
    comparisons=linear(pop,rows)
    comparisons.to_parquet(out/'contrasts.parquet',index=False)
    hit=comparisons[comparisons.family.notna()].copy()
    assert len(hit)==24
    main=(comparisons.metric==comparisons.axis.map(CFG['primary']))
    comparisons[main].to_csv(out/'factorization.csv',index=False)
    comparisons[comparisons.metric.isin(['full','slow','fixed','total'])].to_csv(out/'simple.csv',index=False)
    mapping={m:i for i,m in enumerate(table.member)}
    def get(axis,net,var,metric):
        j=AXES.index(axis)
        m=[mapping[row_id(net,var,s)] for s in SEEDS]
        return matrix[:,j,:,ALL.index(metric)][:,m]
    for axis in AXES:
        assert x.xs(axis,level='axis').index.equals(pd.MultiIndex.from_frame(ids[['flight','window']]))
    conditions(pop,x,get,14)
    groups=pd.read_csv(out/'e14_groups.csv')
    interaction=groups[groups.family.notna()].copy()
    assert len(interaction)==8
    result=pd.concat([hit,interaction],ignore_index=True)
    result.to_csv(out/'primary.csv',index=False)
    print(result[['family','network','axis','contrast','estimate','sim_lo','sim_hi','same','seed17','seed29','seed43']].to_string(index=False))
    dump(out/'matrix.json',dict(closure=closure,complex_identity=worst,counts=result.family.value_counts().to_dict()))
