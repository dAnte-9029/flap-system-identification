"""Matched flight contrasts on native clocks. Keep all signed terms."""
from infer import *
sys.path.insert(0,str(V9/'e7'))
import analyze as e7

PERIODS=['full','0-0.2','0.2-0.5','0.5-1','1-2']


def fixed_scores(pop,native,ids,models,folder):
    """Reuse the E7 selection, quadrature and joint order 1–3 projection."""
    arms=['raw','q_25_0','vD_25_0']
    paths=[]
    for k in models:
        with np.load(folder/(k+'.npz')) as z:
            paths.append(np.stack([z['trajectory_'+a] for a in arms],2))
    paths=np.concatenate(paths,2)
    out=np.empty((len(ids),len(models),len(arms),6))
    scope=pd.read_parquet(V9/'e7'/pop/'screen.parquet').query('max_order>=3 and window_has_two_order3')
    selected={(w,ch):dict(zip(g.cycle,g.samples)) for (w,ch),g in scope.groupby(['window','channel'])}
    assert len(selected)==2*len(ids)
    for trace,g in ids.groupby('trace'):
        with np.load(native/(trace+'.npz')) as z:
            data=dict(z)
        for row in g.itertuples():
            t0=row.decision_us*1e-6
            for j,ch in enumerate('vw'):
                clock=data['t'+ch]
                sl,ix,a=nodes(clock,t0)
                p=data['phi'+ch][sl]
                assert np.all(np.diff(p)>0)
                cycles=selected[row.window,ch]
                assert len(cycles)>=2
                keep=[]
                for cycle,count in sorted(cycles.items()):
                    idx=np.flatnonzero((p>=cycle*e7.TAU)&(p<(cycle+1)*e7.TAU))
                    assert len(idx)==count
                    keep.extend(idx)
                pred=e7.trajectory(paths,row.Index,j,ix+a)
                raw=data['raw'+ch]
                avg,y=e7.filtered_prediction(clock,raw,data['left'+ch][sl],sl.start,sl.stop,pred,
                                             t0,data['pub'+ch],np.ones(len(p),bool))
                np.testing.assert_allclose(y,data['avg'+ch][sl],atol=2e-6)
                signal=(pred-avg)-(raw[sl]-y)[:,None]
                fixed=e7.fit(e7.design(p[keep],3),signal[keep].reshape(len(keep),-1))[0]
                out[row.Index,:,:,3*j:3*j+3]=(fixed**2).mean(0).reshape(len(models),3,3)
    np.save(folder/'fixed.npy',out)
    return out


def history(pop,ids,raw,avg,folder):
    summary=[]
    arrays={}
    for axis,dose,shift in treatments():
        _,info=modify(raw,avg,AXES.index(axis),dose,shift)
        key=tag(axis,dose,shift)
        arrays[key]=np.stack(list(info.values()),1)
        row=dict(input_axis=axis,dose=dose,shift=shift,zero=int((info['norm']==0).sum()),
                 max_mean_error=info['mean_error'].max(),max_norm_error=info['norm_error'].max())
        for k in ['corr','jump0','jump','fd0','fd']:
            v=info[k]
            row[k+'_median']=np.nanmedian(v)
            row[k+'_p95']=np.nanquantile(v,.95)
        for k in ['jump','fd']:
            row[k+'_change']=pd.Series(info[k]-info[k+'0']).groupby(ids.flight).mean().mean()
        summary.append(row)
    np.savez(folder/'history.npz',columns=list(info),**arrays)
    pd.DataFrame(summary).to_csv(RES/pop/'history.csv',index=False)


def e10_stats(pop,df):
    tests=Tests()
    for (source,axis,period),g in df.groupby(['input_axis','axis','period']):
        metrics=['raw','treated','L']
        if period!='fixed':
            metrics+=['shift_mean','K']
            if source in ['q','vD']:
                metrics+=['small','L_small']
        main=source==axis=='q' and period=='full'
        values={}
        for m in MODELS:
            x=g[g.model==m].set_index(['flight','seed']).sort_index()
            values[m]={k:x[k].unstack()[SEEDS].values for k in metrics}
            for term,y in values[m].items():
                tests.add(y,input_axis=source,axis=axis,period=period,ref=m,other='self',term=term,
                          primary=main and term=='L' and m in R)
        for r in R:
            for other in ['mlp',*LEADS]:
                first,second=(r,other) if other=='mlp' and source in ['q','vD'] else (other,r)
                for term in metrics:
                    tests.add(values[first][term]-values[second][term],input_axis=source,axis=axis,
                              period=period,ref=first,other=second,term=term,
                              primary=main and other=='mlp' and term in ['L','K'])
    t=tests.table(6)
    t.to_csv(RES/pop/'e10_effects.csv',index=False)
    return t


def e11_stats(pop,df):
    tests=Tests()
    modes=CFG['E11']['modes']
    for axis,g in df.groupby('axis'):
        vals={}
        for m in MODELS:
            x=g[g.model==m].set_index(['flight','seed']).drop(columns=['axis','model']).sort_index()
            vals[m]={k:x[k].unstack()[SEEDS].values for k in x}
            for term,y in vals[m].items():
                tests.add(y,axis=axis,ref=m,other='self',term=term,primary=False)
        for m,k in pairs(axis):
            main=m in CFG['E11']['primary'].get(axis,[]) and k in LEADS
            for term in vals[m]:
                tests.add(vals[m][term]-vals[k][term],axis=axis,ref=m,other=k,term=term,
                          primary=main and term in modes)
    t=tests.table(24)
    t.to_parquet(RES/pop/'e11_all.parquet',index=False)
    tab=t[t.term.isin(modes)].copy()
    tab['rank']=tab.query("other=='self'").groupby(['term','axis']).estimate.rank()
    tab.to_csv(RES/pop/'e11_modes.csv',index=False)
    return tab


def summarize(pop,native,ids,data,folder,models):
    out=RES/pop
    history(pop,ids,*data[:2],folder)
    fixed=fixed_scores(pop,native,ids,models,folder)
    print('E7 fixed projections complete',flush=True)
    e10=[]
    e11=[]
    extremes=[]
    ref=pd.read_parquet(out/'e9_flight_seed.parquet')
    err=0.
    def flight(x):
        return pd.DataFrame(x,columns=AXES).groupby(ids.flight).mean()
    for i,(k,(r,_)) in enumerate(models.items()):
        with np.load(folder/(k+'.npz')) as z:
            outside=z['outside_max']
            for j,axis in enumerate(AXES):
                col=outside[:,j]
                where=col.argmax()
                first=z['outside_first'][:,j]
                extremes.append(dict(model=r.model,seed=r.seed,axis=axis,windows=len(col),
                    outside=int((col>0).sum()),max_excess=col.max(),window=ids.window[where],
                    value=z['outside_value'][where,j],peak_s=.02*z['outside_peak'][where,j],
                    earliest_s=.02*first[first>0].min() if col.max()>0 else np.nan,
                    median_first_s=.02*np.median(first[first>0]) if col.max()>0 else np.nan))
            terms={key:flight(z[key]).stack() for key in z.files
                   if z[key].ndim==2 and key not in ['outside_first','outside_value','outside_peak','outside_max']}
            df=pd.DataFrame(terms).rename_axis(['flight','axis']).reset_index()
            e11.append(df.assign(model=r.model,seed=r.seed))
            base=flight(fixed[:,i,0]).stack()
            old=ref.fixed.xs((r.model,r.seed),level=['model','seed']).reindex(base.index)
            assert np.isfinite(old).all()
            err=max(err,abs(base-old).max())
            np.testing.assert_allclose(base,old,atol=1e-10,rtol=0)
            for source in CFG['E10']['axes']:
                targets=['q','vD'] if source in ['q','vD'] else [source]
                arms={'raw':z['raw'],'treated':z[tag(source,.25,0)]}
                shifts=[]
                for sh in CFG['E10']['shifts']:
                    key=f'shift{sh}'
                    arms[key]=z[tag(source,.25,sh)]
                    shifts.append(key)
                arms['shift_mean']=np.mean([arms[key] for key in shifts],axis=0)
                arms['L']=arms['treated']-arms['raw']
                arms['K']=arms['treated']-arms['shift_mean']
                if source in ['q','vD']:
                    arms['small']=z[tag(source,.1,0)]
                    arms['L_small']=arms['small']-arms['raw']
                for j,period in enumerate(PERIODS+(['fixed'] if source in ['q','vD'] else [])):
                    if period=='fixed':
                        tr=fixed[:,i,1 if source=='q' else 2]
                        group=dict(raw=fixed[:,i,0],treated=tr,L=tr-fixed[:,i,0])
                    else:
                        group={key:v[:,j] for key,v in arms.items()}
                    frame=pd.DataFrame({key:flight(v)[targets].stack() for key,v in group.items()})
                    e10.append(frame.rename_axis(['flight','axis']).reset_index().assign(
                        model=r.model,seed=r.seed,input_axis=source,period=period))
    d10,d11=[pd.concat(lst,ignore_index=True) for lst in (e10,e11)]
    assert len(d10)==len(models)*POPS[pop][0]*34 and not d10.duplicated(KEY+['input_axis','period']).any()
    assert len(d11)==len(models)*POPS[pop][0]*6 and not d11.duplicated(KEY).any()
    raw=d10[d10.period=='full'].set_index(KEY)
    raw_err=abs(raw.raw-ref.A.reindex(raw.index)).max()
    assert raw_err<1e-10,raw_err
    d10.to_parquet(out/'e10_flight_seed.parquet',index=False)
    d11.to_parquet(out/'e11_flight_seed.parquet',index=False)
    pd.DataFrame(extremes).to_csv(out/'excursions.csv',index=False)
    t10=e10_stats(pop,d10)
    t11=e11_stats(pop,d11)
    summary={'fixed_baseline_error':err,'raw_baseline_error':raw_err}
    for name,table in [('E10',t10),('E11',t11)]:
        primary=table[table.primary]
        summary[name]=dict(critical=primary.critical.iloc[0],family=len(primary),zero_sd=int(primary.zero_sd.sum()))
        print(primary[['ref','other','axis','term','estimate','sim_lo','sim_hi']].to_string(index=False))
    summary['cache']={str(p.relative_to(HERE)):digest(p) for p in [folder/'fixed.npy',folder/'history.npz']}
    return summary
