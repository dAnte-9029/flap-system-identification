"""All functions use flight-sorted paired draws. Never resample overlapping windows."""
from setup12 import *
from functools import lru_cache

CONTROL=['slow_range','control_range','frequency_hz','period_cv','motion_rms']

@lru_cache(None)
def weights(pop):
    n=POPS[pop][0]
    cfg=CFG['bootstrap']
    ix=np.random.default_rng(cfg['seed']).integers(n,size=(cfg['draws'],n))
    counts=np.array([np.bincount(row,minlength=n) for row in ix])
    fl,_,info=archive.roster(pop)
    dates=info.set_index('flight_id').loc[fl,'flight_date']
    days=pd.get_dummies(dates,dtype=float)
    w=np.vstack([np.ones(n),np.eye(n),1-np.eye(n),days.values.T,counts])
    return w/w.sum(1,keepdims=True),fl,days.columns.tolist()


def describe(pop,values,seeds=None,family=None):
    # rows: pooled, each flight, leave-one-out, each date, then bootstrap
    w,fl,days=weights(pop)
    assert values.shape[0]==len(w) and np.isfinite(values).all()
    n=len(fl)
    center=values[0]
    individual=values[1:1+n]
    loo=values[1+n:1+2*n]
    draws=values[1+2*n+len(days):]
    sd=draws.std(0,ddof=1)
    sd[np.ptp(draws,0)==0]=0
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    df=pd.DataFrame(dict(estimate=center,lo=lo,hi=hi,n=n,same=(center*individual>0).sum(0),
             loo_min=loo.min(0),loo_max=loo.max(0),sd=sd,zero_sd=sd==0,
             minimum=individual.min(0),maximum=individual.max(0),
             min_flight=np.array(fl)[individual.argmin(0)],max_flight=np.array(fl)[individual.argmax(0)]))
    for i,day in enumerate(days):df['date_'+day]=values[1+2*n+i]
    if seeds is not None:
        for j,s in enumerate(SEEDS):df[f'seed{s}']=seeds[:,j]
    if family is not None:
        good=sd>0
        c=np.quantile(np.max(abs((draws[:,good]-center[good])/sd[good]),axis=1),.95) if good.any() else 0.
        df=df.assign(family=family,critical=c,sim_lo=center-c*sd,sim_hi=center+c*sd)
    return df


def linear(pop,rows):
    results=[]
    for family in sorted({r.get('family','') for r,x in rows}):
        subset=[(r,x) for r,x in rows if r.get('family','')==family]
        if family:assert len(subset)==CFG['families'][family]
        for start in range(0,len(subset),160):
            tags,arr=zip(*subset[start:start+160])
            x=np.stack(arr,axis=1)
            assert x.shape==(POPS[pop][0],len(arr),3)
            tab=describe(pop,weights(pop)[0]@x.mean(2),x.mean(0),family or None)
            results.append(pd.concat([pd.DataFrame(tags).drop(columns='family',errors='ignore'),tab],axis=1))
    return pd.concat(results,ignore_index=True)


def residual_corr(w,grams,k):
    """Partial out common controls simultaneously for many paired outcomes."""
    n,d,_=grams.shape
    g=(w@grams.reshape(n,-1)).reshape(-1,d,d)
    xx=g[:,k,k]
    xy=g[:,k,k+1:]
    yy=g.diagonal(axis1=1,axis2=2)[:,k+1:]
    if k:
        x=g[:,:k,k:]
        beta=np.linalg.solve(g[:,:k,:k],x)
        xx=xx-(x[:,:,0]*beta[:,:,0]).sum(1)
        xy=xy-(x[:,:,0:1]*beta[:,:,1:]).sum(1)
        yy=yy-(x[:,:,1:]*beta[:,:,1:]).sum(1)
    assert xx.min()>0 and yy.min()>0
    return xy/np.sqrt(xx[:,None]*yy)


def partial(pop,features,predictor,outcomes,specs,axis,diagnostics):
    # Y columns represent seed-mean costs followed by individual seed costs.
    w,fl,days=weights(pop)
    names=list(outcomes)
    y=np.stack(list(outcomes.values()),1)
    assert y.shape==(len(features),len(names),3)
    results=[]
    for spec,controls in specs.items():
        x=features[controls+[predictor]]
        z=np.column_stack((x,y.mean(2),y.reshape(len(x),-1)))
        groups=features.groupby(level='flight',sort=True).indices
        assert list(groups)==fl
        grams=[]
        for f,idx in groups.items():
            ranks=pd.DataFrame(z[idx]).rank().values
            sd=ranks.std(0)
            scaled=(ranks-ranks.mean(0))/np.where(sd>0,sd,1)
            gram=scaled.T@scaled/len(idx)
            cond=np.linalg.cond(gram[:x.shape[1],:x.shape[1]])
            diagnostics.append(dict(flight=f,axis=axis,feature=predictor,spec=spec,condition=cond,
                    strong=cond>100,zero_sd=int((sd==0).sum()),windows=len(idx)))
            grams.append(gram)
        grams=np.stack(grams)
        m=len(names)
        corr=residual_corr(w,grams[:,:x.shape[1]+m,:x.shape[1]+m],len(controls))
        seeds=residual_corr(w[:1],grams,len(controls))[0,m:].reshape(m,3)
        tab=describe(pop,corr,seeds)
        results.append(pd.concat([pd.DataFrame(names,columns=['network','contrast','metric','cost']),
                          tab.assign(axis=axis,feature=predictor,spec=spec)],axis=1))
    return pd.concat(results,ignore_index=True)


def conditions(pop,features,get,stage):
    """get(axis, model, variant, metric) returns window x seed MSE in feature order."""
    rows=[]; corrs=[]; detailed=[]; diagnostics=[]
    for axis in AXES:
        x=features.xs(axis,level='axis')
        spec={'none':[],'five':CONTROL,'seven':CONTROL+['fixed_rms','stability']}
        contrasts=['MLP'] if stage==12 else ['FU','RC']
        predictors=['P'] if stage==12 else (['slow_range'] if axis in ['vN','vE'] else ['P','stability'])
        metrics=['full','total','fixed'] if stage==12 else ['full',CFG['primary'].get(axis,'fixed')]
        for predictor in predictors:
            selection=[]
            for f,ix in x.groupby(level='flight').indices.items():
                rank=x[predictor].values[ix].argsort(kind='stable')
                n=len(ix)//3
                assert n and x[predictor].values[ix[rank[n-1]]]<x[predictor].values[ix[rank[-n]]]
                selection.append((f,ix[rank[:n]],ix[rank[-n:]]))
            outcomes={}
            for net,var,metric in itertools.product(R,contrasts,metrics):
                b=get(axis,net,'RU',metric)
                a=get(axis,net,var,metric)
                assert (a>0).all() and (b>0).all()
                vals=dict(candidate=a,reference=b,absolute=a-b,log=np.log(a/b))
                for cost,arr in vals.items():
                    if cost in ('absolute','log'):outcomes[net,var,metric,cost]=arr
                    lo=np.stack([arr[l].mean(0) for f,l,h in selection])
                    hi=np.stack([arr[h].mean(0) for f,l,h in selection])
                    tag=dict(axis=axis,network=net,contrast=var,metric=metric,feature=predictor,cost=cost)
                    for group,v in [('low',lo),('high',hi),('difference',hi-lo)]:
                        main=(stage==14 and axis in ['vD','q'] and predictor=='P' and metric=='fixed' and cost=='log' and group=='difference')
                        rows.append((dict(**tag,group=group,family='P_log_high_low' if main else ''),v))
                    for i,(f,l,h) in enumerate(selection):
                        for j,s in enumerate(SEEDS):
                            detailed.append(dict(**tag,flight=f,seed=s,n_group=len(l),low=lo[i,j],high=hi[i,j]))
            adjust=spec if predictor=='P' else {'adjusted':[k for k in CONTROL if k!=predictor]+(['P'] if predictor=='stability' else [])}
            corrs.append(partial(pop,x,predictor,outcomes,adjust,axis,diagnostics))
    out=RES/pop
    pd.DataFrame(detailed).to_parquet(out/f'e{stage}_groups_flight_seed.parquet',index=False)
    pd.DataFrame(diagnostics).to_csv(out/f'e{stage}_conditioning.csv',index=False)
    linear(pop,rows).to_csv(out/f'e{stage}_groups.csv',index=False)
    result=pd.concat(corrs,ignore_index=True)
    result.to_csv(out/f'e{stage}_partial.csv',index=False)
    return result
