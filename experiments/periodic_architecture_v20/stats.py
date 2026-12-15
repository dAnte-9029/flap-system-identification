"""Flight-paired inference and pre-specified E33 ranking."""
from run import *
AX=['vN','vE','vD','p','q','r']
C=['vN_mean','vE_mean','vD_fixed','q_fixed']+['RAW_'+a for a in AX]
SPAN=['Short','E30_1','E30_2','E30_3','Multi']
GAP={T:['Multi','E31_1','Coarse'],F:['Multi','E31_1','E31_2','Coarse','E31_3']}
MAIN={T:('Coarse','E31_2'),F:('E31_5','E31_4')}
ORDER=('E32_4','E32_5')
HIST='historical_holdout'

def weights(n):
    ix=np.random.default_rng(17).integers(n,size=(2000,n))
    return np.vstack([np.ones(n),[np.bincount(i,minlength=n) for i in ix]])/n

def arrays(pop,df):
    flights=sorted(df.flight.unique())
    n=len(flights)
    assert n==(28 if pop==HIST else 27)
    w=weights(n)
    path=HERE.parent/'periodic_architecture_v7/results'/pop
    hold=pd.read_parquet(path/'original/flight_mse.parquet').query(
        "variant=='moving' and model=='persistence' and path=='raw_hold' and scope=='full' and horizon==2").set_index('flight',verify_integrity=True).loc[flights,AX]
    persistence=np.sqrt(w@hold.to_numpy())
    check=pd.read_parquet(path/'statistics_all.parquet').query(
        "model=='persistence' and path=='raw_hold' and scope=='full' and horizon==2 and kind=='rmse'").set_index('metric').loc[AX,'value']
    np.testing.assert_allclose(persistence[0],check)
    hold.to_csv(R/f'{pop}_persistence_mse.csv')
    res={}
    for key,d in df.groupby(['network','variant']):
        seeds=sorted(d.seed.unique())
        assert seeds in ([17],list(SEEDS))
        sub=d.set_index(['flight','seed','axis'],verify_integrity=True)
        def cube(col,axes):
            idx=pd.MultiIndex.from_product([flights,seeds,axes])
            return sub.loc[idx,col].to_numpy().reshape(n,len(seeds),-1)
        x=np.concatenate([cube('slow',['vN','vE']),cube('fixed',['vD','q']),cube('full',AX)],2)
        rm=np.sqrt((w@x.reshape(n,-1)).reshape(len(w),len(seeds),-1))
        # First four rows are the center and individual seeds, then paired draws.
        z=np.vstack([rm[:1].mean(1),rm[0],rm[1:].mean(1)])
        denom=np.vstack([np.repeat(persistence[:1],1+len(seeds),0),persistence[1:]])
        res[key]=np.column_stack([z,(z[:,4:]/denom).mean(1)])
    return res

def delta(z,b):
    d=100*(z/b-1)
    return np.column_stack([d[:,:2].mean(1),d[:,2:4].mean(1),d[:,-1],d[:,:-1]])

def contrasts(x):
    rows=[]
    for (m,v),z in x.items():
        refs=[OLD[m],'Multi']
        if v in SPAN[1:]:
            refs.append(SPAN[SPAN.index(v)-1])
        for num,den in [MAIN[m],ORDER,('E32_3','E32_2')]:
            if v==num:
                refs.append(den)
        if (m,v) in pairs:
            refs.append(pairs[m,v])
        for ref in dict.fromkeys(refs):
            if (m,ref) not in x:
                continue
            for i,s in enumerate(['avg',*SEEDS] if len(z)==2004 else [17]):
                if len(x[m,ref])==2002 and s!=17:
                    continue
                k=i if len(z)==2004 else 1
                d=delta(z[k:k+1],x[m,ref][k:k+1])[0]
                rows.append(dict(network=m,variant=v,seed=str(s),reference=ref,A=d[0],P=d[1],G=d[2],
                                 S=z[k,-1],**dict(zip(C,z[k])),**dict(zip([c+'_pct' for c in C],d[3:]))))
    return pd.DataFrame(rows)

def tests(x,primary=None):
    rows=[];draw=[]
    def add(name,a,sign):
        assert len(a)==2004
        rows.append(dict(network=m,test=name,sign=sign,s17=a[1],s29=a[2],s43=a[3]))
        draw.append(np.r_[a[0],a[4:]])
    for m in (T,F):
        def effect(v,b='Multi'):
            return delta(x[m,v],x[m,b]).T
        if primary:
            for name,a in zip('APG',effect(primary[m],OLD[m])):
                add(primary[m]+'_'+name,a,-1)
            continue
        t=np.log2(np.array([160,240,320,480,600])/160)
        t-=t.mean()
        a,p=np.einsum('i,ijk->jk',t,np.stack([effect(v)[:2] for v in SPAN]))/(t@t)
        add('E30_A',a,-1)
        add('E30_A-P',a-p,-1)
        a,p=effect(*MAIN[m])[:2]
        add('E31_P',p,1)
        add('E31_P-A',p-a,1)
        if m==T:
            add('E32_vD',effect(*ORDER)[5],-1)
    y=np.stack(draw,1)
    assert y.shape==(2001,6 if primary else 9) and np.isfinite(y).all()
    se=y[1:].std(0,ddof=1)
    assert (se>0).all()
    k=np.quantile(np.abs((y[1:]-y[0])/se).max(1),.95)
    d=pd.DataFrame(rows).assign(estimate=y[0],lo=y[0]-k*se,hi=y[0]+k*se,critical=k)
    d['stable']=(d[['s17','s29','s43','lo','hi']].mul(d.sign,axis=0)>0).all(axis=1)
    if primary:
        d=d.rename(columns={'stable':'holdout_all_seeds_and_interval'})
        dev=pd.read_csv(R/'development_metrics.csv')
        for i,r in d.iterrows():
            v,k=r.test.split('_')
            sub=dev[(dev.variant==v)&(dev.reference==OLD[r.network])].set_index('seed')
            for seed in ['29','43']:
                d.loc[i,'dev'+seed]=sub.loc[seed,k]
        d['criterion']=(d.dev29<0)&(d.dev43<0)&(d.hi<0)
    print(d.round(4).to_string(index=False))
    return d

def rank(table):
    rows=[]
    for m in [T,F]:
        pool=table[
            (table.network==m)&(table.seed=='17')&(table.reference==OLD[m])&table.variant.isin([v for a,v in pairs if a==m])].copy()
        pool['worst']=pool[['A','P','G']].max(axis=1)
        pool['average']=(pool.A+pool.P)/2
        pool['params']=[tuple(tuple(l) for l in layers(m,CONFIG[m][v])) for v in pool.variant]
        pool=pool.sort_values(['worst','average','G','params']).reset_index(drop=True)
        pool['rank']=pool.index+1
        pool['pareto']=[not ((pool.A<=r.A)&(pool.P<=r.P)&((pool.A<r.A)|(pool.P<r.P))).any() for r in pool.itertuples()]
        pool['pair']=[pairs[m,v] for v in pool.variant]
        pool['round']=[groups[m,v] for v in pool.variant]
        print(pool[['network','variant','pair','rank','pareto','A','P','G','worst']].round(3).to_string(index=False))
        rows.append(pool)
    return pd.concat(rows,ignore_index=True)

def select(ranked):
    rows=[]
    for m,d in ranked.groupby('network'):
        why={}
        def add(v,reason):
            if v in d.variant.values and (len(why)<6 or v in why):
                why.setdefault(v,[]).append(reason)
        best=d.iloc[0]
        add(best.variant,'primary')
        for k in 'APG':
            add(d.loc[d[k].idxmin(),'variant'],'min_'+k)
        add(best.pair,'matched')
        for v in d[d.pair==best.variant].variant:
            add(v,'matched')
        for r in d.itertuples():
            if r.pareto and r.variant not in why:
                add(r.variant,'front')
        for v in d.variant:
            if v not in why:
                add(v,'rank')
        rows.append(d.assign(selected=d.variant.isin(why),reason=['+'.join(why.get(v,[])) for v in d.variant]))
    return pd.concat(rows)

def analyze(stage):
    pop=HIST if stage==HIST else 'development'
    parts=['reuse','fixed']
    if stage!='fixed':
        parts+=sorted(g for g in set(groups.values()) if g.startswith('round') and (not stage.startswith('round') or g<=stage))
    if stage=='confirm':
        parts+=['confirm']
    if pop==HIST:
        parts=[HIST]
    df=pd.concat([pd.read_parquet(R/f'{g}.parquet') for g in parts])
    x=arrays(pop,df)
    table=contrasts(x)
    table.to_csv(R/f'{pop}_metrics.csv',index=False)
    if stage in ('fixed',HIST):
        tests(x).to_csv(R/f'{pop}_tests.csv',index=False)
        if stage=='fixed':
            old=pd.read_csv(HERE.parent/'periodic_architecture_v19/results.csv').set_index(['network','variant'])
            now=table.query("seed=='avg' and reference=='Multi'").set_index(['network','variant']).loc[old.index]
            np.testing.assert_allclose(now[['A','P','S',*C]],old[['A','P','normalized_error_score',*C]],rtol=1e-5,atol=1e-7)
        else:
            main=pd.read_csv(R/'selection.csv').query("rank==1").set_index('network').variant.to_dict()
            tests(x,main).to_csv(R/'primary_tests.csv',index=False)
    elif stage!='confirm':
        r=rank(table)
        if stage=='lock':
            assert not (R/'selection.csv').exists()
            select(r).to_csv(R/'selection.csv',index=False)
        else:
            r.to_csv(R/f'{stage}_ranking.csv',index=False)

if __name__=='__main__':
    analyze(sys.argv[1])
