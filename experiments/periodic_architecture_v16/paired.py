"""Paired flight resampling with fixed seeds and four simultaneous families."""
from e25 import *

metrics = ['A','J','P','K','Delta']
sizes = dict(main=14,sign=8,path=16,harmonic=8)


def analyze(pop, preliminary=False):
    out = O/pop
    d = pd.read_parquet(out/'table.parquet')
    if not preliminary:
        d = pd.concat([d,pd.read_parquet(out/'harmonic.parquet')])
        paths = pd.read_parquet(out/'path.parquet')
    assert not d.duplicated(['stage','condition','axis',*keys]).any()
    flights = sorted(d.flight.unique())
    n = len(flights)
    bs = cfg['bootstrap']
    weights = np.vstack([np.ones(n),np.random.default_rng(bs['seed']).multinomial(
        n,np.full(n,1/n),bs['draws'])])/n
    records, families, check = [], {}, {}
    old = pd.read_parquet(V/'results'/pop/'effects.parquet').set_index(
        ['stage','route','effect','axis'],verify_integrity=True)
    for (stage,axis),group in d.groupby(['stage','axis']):
        x = {}
        grid = pd.MultiIndex.from_product([seeds,flights])
        windows = int(group.windows.sum()//(6*len(cfg[stage])))
        assert windows==pops[pop][1 if stage=='E23' else 3]

        def sample(frame,col):
            z = frame.set_index(['seed','flight'],verify_integrity=True).sort_index()
            assert z.index.equals(grid)
            return z[col].values.reshape(3,n)@weights.T

        for (m,key),frame in group.groupby(['model','condition']):
            name = labels[key] if stage=='E23' else 'subC' if key=='input_C' else labels[key]
            for col in metrics:
                x[m,name,col] = sample(frame,col)
            compare(check,'closure',x[m,name,'Delta'],x[m,name,'P']+x[m,name,'K'])
        for m in models:
            if stage=='E23' and not preliminary:
                frame = paths[(paths.axis==axis)&(paths.model==m)]
                for col in ['T','I','r2','net']:
                    x[m,'path',col] = sample(frame,col)
            if stage=='E24':
                x[m,'H','reconstruction'] = sample(group[(group.model==m)&(
                    group.condition=='input_H')],'reconstruction')
            contrasts = [('C','plus','minus_plus'),('both','base','both_base')] if stage=='E23' else [('H','N','H_N')]
            for a,b,label in contrasts:
                for col in metrics[1:]:
                    x[m,label,col] = x[m,a,col]-x[m,b,col]
        for model,label,col in list(x):
            if model==models[0]:
                x['diff',label,col] = x[models[1],label,col]-x[models[0],label,col]

        def emit(m,label,col,a,seedvals):
            lo,hi = np.quantile(a[1:],[.025,.975])
            assert np.isfinite(a).all() and np.isfinite(seedvals).all()
            row = dict(population=pop,stage=stage,axis=axis,model=m,contrast=label,metric=col,
                       flights=n,windows=windows,points=pops[pop][2 if stage=='E23' else 4],
                       estimate=a[0],lo=lo,hi=hi,**{f'seed{s}':v for s,v in zip(seeds,seedvals)})
            records.append(row)
            for fam,names in cfg['families'].items():
                if preliminary and fam=="path": continue
                if f'{m}.{label}.{col}' in names or (m in models and f'net.{label}.{col}' in names):
                    families.setdefault(fam,[]).append((row,a))
            if col=='Delta' and label in ('C','B','D','base','both','H','N','subC'):
                route = label if label in ('base','both') else 'input'
                code = label[-1] if route=='input' else 'C'
                effect = ('X_' if m=='diff' else ('TCN_' if m=='tcn' else 'Transformer_')+'U_')+code
                cols = ['estimate','seed17','seed29','seed43']
                compare(check,'minus_U_X',[row[k] for k in cols],-old.loc[(stage,route,effect,axis),cols].to_numpy(float))

        for (m,label,col),v in x.items():
            emit(m,label,col,v.mean(0),v[:,0])
            if col=='P' and m in models and label not in ('H_N','minus_plus','both_base'):
                k = x[m,label,'K']
                if v.min()>cfg['lambda_min_P']:
                    emit(m,label,'lambda',-k.mean(0)/(2*v.mean(0)),-k[:,0]/(2*v[:,0]))
    for fam,items in families.items():
        assert len(items)==sizes[fam]
        rows,values = zip(*items)
        a = np.stack(values,axis=1)
        sd = a[1:].std(0,ddof=1)
        ok = (np.ptp(a[1:],0)>0)&(sd>0)
        critical = np.quantile(np.max(abs((a[1:,ok]-a[0,ok])/sd[ok]),axis=1),.95) if ok.any() else np.nan
        for r,margin,good in zip(rows,critical*sd,ok):
            v = r['estimate']
            consistent = all(v*r[f'seed{s}']>0 for s in seeds)
            stable = good and consistent and abs(v)>margin
            r.update(family=fam,critical=critical,sim_lo=v-margin if good else None,
                     sim_hi=v+margin if good else None,zero_sd=not good,consistent=consistent,
                     verdict=('positive' if v>0 else 'negative') if stable else 'unresolved')
    df = pd.DataFrame(records)
    assert not df.duplicated(['stage','axis','model','contrast','metric']).any()
    main = df.dropna(subset=['family'])
    assert len(main)==(22 if preliminary else 46)
    if preliminary:
        df.to_parquet(C/(pop+'.parquet'),index=False)
    else:
        saved = pd.read_parquet(C/(pop+'.parquet'))
        shared = df[df.contrast.isin(saved.contrast)].reset_index(drop=True)
        # The preliminary table has no path-family labels or simultaneous bounds.
        pd.testing.assert_frame_equal(saved.loc[:,:'seed43'],shared.loc[:,:'seed43'],check_exact=True)
        decided = saved.family.notna()
        pd.testing.assert_frame_equal(saved[decided],shared[decided],check_exact=True)
        df.to_parquet(out/'effects.parquet',index=False)
    dump(out/'table_checks.json',check)
    return main
