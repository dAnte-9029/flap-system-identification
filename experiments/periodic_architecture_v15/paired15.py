from common15 import *
t,f=models
def analyze(pop):
    out=O/pop
    frame=pd.read_parquet(out/'flight_seed.parquet')
    table=[];families={};primary={}
    for family,kinds in cfg['families'].items():
        for name in kinds:primary[name]=family
    for stage,df in frame.groupby('stage'):
        flights=sorted(df.flight.unique());n=len(flights)
        w=np.vstack([np.ones(n),np.random.default_rng(17).multinomial(n,np.full(n,1/n),2000)])/n
        grid={}
        for (m,key,metric),g in df.groupby(['model','condition','metric']):
            z=g.set_index(['seed','flight'],verify_integrity=True).sort_index()
            assert z.index.equals(pd.MultiIndex.from_product([SEEDS,flights]))
            cols=['norm'] if z.norm.notna().all() else AXES
            values=z[cols].values.reshape(3,n,len(cols))
            assert np.isfinite(values).all()
            grid[m,key,metric]=w@values
        def emit(name,x,route='',family='',root=False,absolute=None):
            a=x.mean(0);seeds=x[:,0]
            if root:a=np.sqrt(a);seeds=np.sqrt(seeds)
            if absolute is not None:
                b,c=absolute
                a=abs(b.mean(0))-abs(c.mean(0))
                seeds=abs(b[:,0])-abs(c[:,0])
            ci=np.quantile(a[1:],[.025,.975],axis=0)
            for i,axis in enumerate(AXES if a.shape[1]==6 else ['norm']):
                row=dict(stage=stage,route=route,effect=name,axis=axis,flights=n,estimate=a[0,i],
                         lo=ci[0,i],hi=ci[1,i],seed17=seeds[0,i],seed29=seeds[1,i],seed43=seeds[2,i])
                if family and axis in cfg['primary_axes']:
                    assert primary[name]==family
                    families.setdefault(family,[]).append((row,a[:,i]))
                table.append(row)
        for (m,key,metric),v in grid.items():
            emit(m+'_'+metric+'_'+key,v,'raw_metrics')
            if metric in ['power','reference_diff_sq','delta_first_sq','raw_shift_sq','avg_shift_sq']:
                emit(m+'_'+metric+'_RMS_'+key,v,'raw_metrics',root=True)
        X={}
        routes={'E22':{'continuous':'BCD'},'E23':{'input':'BCD','base':'BCD','both':'BCD'},'E24':{'input':'CHN'}}[stage]
        for route,keys in routes.items():
            def J(m,z):
                key=z if z=='A' or stage=='E22' else route+'_'+z
                return grid[m,key,'J']
            gaps={z:J(f,z)-J(t,z) for z in 'A'+keys}
            for z,gap in gaps.items():emit('G_'+z,gap,route)
            for z in keys:
                u={m:J(m,'A')-J(m,z) for m in models}
                for m,label in zip(models,['TCN','Transformer']):
                    fam=''
                    if m==f and route=='input':
                        if stage=='E23' and z in 'BC':fam='main'
                        if stage=='E24' and z=='H':fam='harmonic'
                    emit(label+'_U_'+z,u[m],route,fam)
                x=gaps['A']-gaps[z]
                strict(x,u[f]-u[t]);X[route,z]=x
                fam='main' if stage=='E23' and route=='input' and z in 'BC' else ''
                if stage=='E24' and z=='H':fam='harmonic'
                emit('X_'+z,x,route,fam)
                emit('abs_gap_reduction_'+z,x,route,absolute=(gaps['A'],gaps[z]))
            if stage!='E24':
                emit('L',X[route,'C']-X[route,'B'],route,'main' if route=='input' else '')
            if stage=='E22':
                for m in models:emit(m+'_interaction',J(m,'A')-J(m,'B')-J(m,'C')+J(m,'D'),route)
        if stage=='E23':
            for z in 'BC':
                emit('input_minus_base_'+z,X['input',z]-X['base',z],'contrast','route')
                emit('both_X_'+z,X['both',z],'contrast','route')
            emit('R_difference',grid[f,'paired','R']-grid[t,'paired','R'],'paired','response')
        if stage=='E24':
            for m in models:
                strict(grid[m,'C','power'],grid[m,'H','power']+grid[m,'N','power']+grid[m,'HN','cross'])
            emit('Transformer_reconstruction',grid[f,'H','reconstruction'],'input','harmonic')
            emit('X_H_minus_N',X['input','H']-X['input','N'],'input','harmonic')
    for fam,items in families.items():
        assert len(items)==2*len(cfg['families'][fam])
        rows,values=zip(*items)
        a=np.stack(values,axis=1);draws=a[1:]
        sd=draws.std(0,ddof=1);good=np.ptp(draws,0)>0
        critical=np.quantile(np.max(abs((draws[:,good]-a[0,good])/sd[good]),axis=1),.95)
        for r,margin,ok in zip(rows,critical*sd,good):
            v=r['estimate']
            consistent=all(v*r[f'seed{s}']>0 for s in SEEDS)
            stable=ok and consistent and abs(v)>margin
            r.update(family=fam,critical=critical,sim_lo=v-margin,sim_hi=v+margin,zero_sd=not ok,
                     consistent=consistent,verdict=('positive' if v>0 else 'negative') if stable else 'unresolved')
    d=pd.DataFrame(table)
    assert not d.duplicated(['stage','route','effect','axis']).any()
    d.to_parquet(out/'effects.parquet',index=False)
    main=d[d.family.notna()].copy()
    assert len(main)==28
    main.to_csv(out/'primary.csv',index=False)
    return main.assign(population=pop)
if __name__=='__main__':
    if len(sys.argv)>1:analyze(sys.argv[1])
    else:pd.concat([analyze(p) for p in POPS]).to_csv(O/'hypotheses.csv',index=False)
