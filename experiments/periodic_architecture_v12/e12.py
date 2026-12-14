"""Rebuild the published C1 table and all autonomous E9 contrasts from E6 and E7 windows."""
from setup12 import *
from paired import linear,describe,weights,conditions
from coefficients import summarize,NAMES


def window_tables(pop):
    win=pd.read_parquet(RES/pop/'windows.parquet')
    ids=json.loads((RES/pop/'native.json').read_text())['members']
    keys=[(f,w,a) for f,w in zip(win.flight,win.window) for a in AXES]
    e6=aligned(pd.read_parquet(V9/'e6'/f'{pop}_windows.parquet'),KEY,keys)
    w=pd.read_parquet(anchored(pop)/'windows_primary.parquet')
    idx=[(*k,m,s) for k in keys for m in MODELS for s in SEEDS]
    data=aligned(w,MKEY,idx)[METRICS]
    data['full']=e6[[f'{m}_C1_{s}_n100' for m in MODELS for s in SEEDS]].to_numpy().ravel()
    truth=pd.read_parquet(LOCAL/pop/'truth.parquet')
    assert e6.index.equals(truth.index) and len(ids)==15
    features=e6.drop(columns=ids).join(truth.drop(columns='slow'))
    features['P']=truth.fixed/truth[TERMS[1:]].sum(1)
    features['fixed_rms']=np.sqrt(truth.fixed)
    assert np.isfinite(features.values).all()
    return features,data


def e9(pop,data):
    out=RES/pop
    table=data.groupby(level=['flight','model','seed','axis']).mean()
    table.to_parquet(out/'e12_flight_seed.parquet')
    rms=table.full.groupby(['axis','model','seed']).mean().pow(.5).groupby(['axis','model']).mean()
    rms.to_csv(out/'rmse.csv')
    v7=pd.read_csv(old(7)/'paper/rankings.csv').query("population==@pop and path=='C1_raw' and training==2 and prediction==2 and metric in @AXES")
    err=strict(rms,aligned(v7.rename(columns={'metric':'axis'}),['axis','model'],rms.index).rmse)
    rows=[];reduce=[]
    def array(model,axis):
        return table.xs((model,axis),level=('model','axis')).sort_index().rename(columns={'full':'A'})
    for axis in AXES:
        for a,b in core.pairs(axis):
            d=array(a,axis)-array(b,axis)
            if axis in CFG['primary']:d['above_half']=d[CFG['primary'][axis]]-.5*d.total
            if axis=='vD':d['fixed_minus_slow']=d.fixed-d.slow
            for term,x in d.items():
                rows.append((dict(axis=axis,ref=a,other=b,term=term),x.to_numpy().reshape(-1,3)))
        for m in R:
            w=weights(pop)[0]
            def matrix(net):return array(net,axis)[TERMS].values.reshape(-1,3,5)
            a,b=matrix('mlp'),matrix(m)
            def change(r,c):
                ratio=1-c/r
                return np.column_stack((ratio,ratio[:,1]-ratio[:,0]))
            vals=change(w@a.mean(1),w@b.mean(1))
            tab=describe(pop,vals,change(a.mean(0),b.mean(0)).T)
            tab['term']=TERMS+['fixed_minus_slow']
            tab['MLP']=list(a.mean((0,1)))+[np.nan]
            tab['RU']=list(b.mean((0,1)))+[np.nan]
            reduce.append(tab.assign(axis=axis,network=m))
    pd.concat(reduce).to_csv(out/'reductions.csv',index=False)
    df=linear(pop,rows)
    key=['axis','ref','other']
    totals=df.query("term=='total'").set_index(key)
    df=df.join(totals[['estimate','lo','hi']].add_prefix('D_'),on=key)
    ok=df.term.isin(METRICS)&((df.D_lo>0)|(df.D_hi<0))
    df.loc[ok,'signed_fraction']=df.estimate[ok]/df.D_estimate[ok]
    df.to_csv(out/'e9.csv',index=False)
    ref=pd.read_csv(old(11)/'results'/pop/'e9_pairs.csv').query("term!='L'")
    k=key+['term']
    assert len(ref)==len(df)
    return dict(v7_rmse=err,e9=strict(df.set_index(k).sort_index().estimate,ref.set_index(k).sort_index().estimate))


def signal(pop,x):
    out=RES/pop
    flight=x.groupby(level=['flight','axis']).mean()
    add=pd.read_csv(out/'truth_harmonics_flight.csv').set_index(['flight','axis','order']).unstack()
    add.columns=[f'{a}_{b}' for a,b in add.columns]
    flight=flight.join(add)
    flight.to_csv(out/'signals_flight.csv')
    means=flight.groupby(level='axis').mean().loc[AXES]
    means.to_csv(out/'signals.csv')
    rows=[]
    for a,b in [('vD','vN'),('vD','vE'),('q','p'),('q','r')]:
        delta=flight.xs(a,level='axis')-flight.xs(b,level='axis')
        for term,y in delta.items():
            rows.append((dict(axis=a,other=b,metric=term),np.tile(y.values[:,None],3)))
    linear(pop,rows).drop(columns=['seed17','seed29','seed43']).to_csv(out/'signal_pairs.csv',index=False)
    print(means[['P','strength','stability','slow_range','fixed_rms','raw_r2']])


def run(pop):
    out=RES/pop
    x,data=window_tables(pop)
    checks=e9(pop,data)
    names=json.loads((out/'native.json').read_text())['members']
    df,checks['coefficient']=summarize(pop,'old',names)
    df['model']=df.member.str.split('_').str[0]
    harms=df.drop(columns='member').groupby(['axis','order','model']).mean(numeric_only=True)
    harms.to_csv(out/'harmonics.csv')
    print(harms.reset_index().query("(axis=='vD' and order==1) or (axis=='q' and order==2)"))
    signal(pop,x)
    def get(axis,net,var,metric):
        m='mlp' if var=='MLP' else net
        a=data.xs((axis,m),level=('axis','model'))[metric].unstack()
        return a.loc[x.xs(axis,level='axis').index,SEEDS].values
    corr=conditions(pop,x,get,12)
    print(corr.query("metric=='full' and spec=='five' and cost=='log'")[['axis','network','estimate','lo','hi']])
    dump(out/'e12.json',checks)
    print(pop,checks)


def both():
    a,b=[pd.read_parquet(RES/p/'windows.parquet') for p in POPS]
    for k in ['flight','window']:assert set(a[k]).isdisjoint(b[k])
    from supplement_stats import details
    for pop in POPS:
        run(pop)
        details(pop)
