from base13 import *
C=yaml.safe_load((D/'research.yaml').read_text())
PRIMARY=C['primary']
K=['flight','network','variant','seed','axis']
COL=['full',*METRICS]
F=paired.weights(DEV)[1]

def aggregate(label,names,offset=0):
    x=np.load(LOCAL/DEV/f'{label}_scores.npy')
    x=x[:,:,offset:]
    win=pd.read_parquet(RES/DEV/'windows.parquet')
    assert x.shape==(2851,6,len(names),17) and win.window.is_unique
    rows=[]
    for i,name in enumerate(names):
        m,v,seed=name.split('_')
        for j,a in enumerate(AXES):
            df=pd.DataFrame(x[:,j,i],columns=COL).groupby(win.flight).mean().reset_index()
            rows.append(df.assign(network=m,variant=v,seed=int(seed),axis=a))
    return pd.concat(rows,ignore_index=True)[K+COL]

def full(df):
    hold=pd.read_parquet(old(7)/'results/development/statistics_all.parquet').query(
        "model=='persistence' and path=='raw_hold' and scope=='full' and horizon==2 and kind=='rmse'").set_index('metric').loc[AXES,'value']
    rms=df.groupby(K[1:]).full.mean().unstack()[AXES]**.5
    rms['velocity']=np.linalg.norm(rms[AXES[:3]],axis=1)
    rms['rate']=np.linalg.norm(rms[AXES[3:]],axis=1)
    rms['relative_score']=(rms[AXES]/hold).mean(1)
    return rms.groupby(level=[0,1]).mean()

def e15():
    names=[]
    for uid in json.loads((RES/DEV/'native.json').read_text())['members']:
        m,_,seed,_=uid.split('_')
        names.append(m+'_'+('RU' if m in R else 'MLP' if m=='mlp' else 'Full')+'_'+seed)
    df=aggregate('old',names)
    keys=['flight','model','seed','axis']
    ids=list(itertools.product(F,MODELS,SEEDS,AXES))
    own=aligned(df.rename(columns={'network':'model'}),keys,ids)
    v8=pd.read_parquet(old(8)/'development_components.parquet').query('start==0 and end==2')
    v9=pd.read_parquet(anchored(DEV)/'flight_seed_components.parquet').query("variant=='primary'")
    checks=dict(v8=strict(own.full,aligned(v8,keys,ids).total),v9=strict(own[METRICS],aligned(v9,keys,ids)[METRICS]))
    tab=full(df).droplevel(1)
    rank=pd.read_csv(old(7)/'paper/rankings.csv').query("population=='development' and training==2 and prediction==2 and path=='C1_raw'")
    checks['table']=strict(tab,rank.pivot(index='model',columns='metric',values='rmse').loc[tab.index,tab.columns])
    tab.to_csv(RES/'table_III.csv')
    path=old(12)/'results/development'
    prev=pd.read_parquet(path/'e14_flight_seed.parquet')
    common=df.query("network not in @LEAD").set_index(K)
    checks['ru']=strict(common[COL],prev.set_index(K,verify_integrity=True).loc[common.index,COL])
    p=pd.read_csv(path/'scores_seed.csv').set_index(K[1:],verify_integrity=True)
    checks['seed']=strict(p[COL],prev.groupby(K[1:])[COL].mean().loc[p.index])
    for row in pd.read_csv(path/'primary.csv').query("contrast=='RC-RU'").itertuples():
        vals=p.xs((row.network,row.axis),level=['network','axis'])[row.metric]
        strict(vals.loc['RC'].mean()-vals.loc['RU'].mean(),row.estimate)
    df=pd.concat([df,prev[prev.variant.isin(['RC','FU','FC'])][K+COL]],ignore_index=True)
    df.to_parquet(RES/'e15.parquet',index=False)
    table=components(df)
    table.to_csv(RES/'anchors.csv')
    strict(table.query("variant in ['RU','MLP','Full']").droplevel(1).loc[MODELS].values.round(6),np.array([[.557463,.520999,.292962,.378386],[.623355,.572604,.116152,.267533],[.595260,.573419,.125707,.279248],[.520854,.496244,.083658,.178165],[.514902,.491998,.096651,.195478]]))
    dump(RES/'anchors.json',checks)
    print(checks,table)
    contrasts(df,True)

def components(df):
    p=df.groupby(K[1:])[COL].mean()
    return pd.DataFrame({a:p.xs(a,level='axis')[c].pow(.5).groupby(level=[0,1]).mean() for a,c in PRIMARY.items()})

def contrasts(df,early=False,stage16=False,stage17=False):
    data=df.set_index(K,verify_integrity=True).sort_index()
    weights=paired.weights(DEV)[0]
    rows=[]
    def get(m,v,a):
        x=data.xs((m,v,a),level=['network','variant','axis'])[PRIMARY[a]].unstack().loc[F,SEEDS].values
        assert np.isfinite(x).all() and x.min()>0
        return weights@x,x.mean(0)
    def add(f,m,v,ref,a,b=None,interaction=False):
        b=b or m
        x,y=get(m,v,a),get(b,ref,a)
        vals=[]
        for i in [0,1]:
            u,w=x[i],y[i]
            effect=u-w
            if interaction:effect=effect-get(m,'PoolH',a)[i]-get(m,'PoolR',a)[i]+2*w
            if i==0:
                u,w=np.sqrt(u).mean(1),np.sqrt(w).mean(1)
                effect=effect.mean(1)
            else:u,w=np.sqrt(u),np.sqrt(w)
            vals.append((effect,100*(u/w-1)))
        meta=dict(network=m,variant=v,base=b,reference=ref,axis=a,term=PRIMARY[a])
        rows.append((f,meta,*[z[0] for z in vals]))
        if not interaction:
            family='F17P' if f=='F17' and ref=='RU' and a in ['vD','q'] else 'percent'
            rows.append((family,meta,*[z[1] for z in vals]))
    for a in PRIMARY:
        for m in ([] if stage17 else LEAD):
            if not stage16:
                for b in (['mlp'] if a in ['vN','vE'] else R):add('F15',m,'Full','MLP' if b=='mlp' else 'RU',a,b)
            if early:continue
            for v in POOL:add('F16',m,v,'Full',a)
            for v in POOL[:2]:add('conditional',m,'PoolBoth',v,a)
            add('F16I',m,'PoolBoth','Full',a,interaction=True)
        if stage16:continue
        for m in R:
            if not stage17:add('prior',m,'RC','RU',a)
            if early:continue
            for v in ['Mean','Current','RU']:add('F17',m,'Separate',v,a)
            for v in ADD[:2]:add('branch',m,v,'RU',a)
    out=[]
    for f in sorted(set(r[0] for r in rows)):
        tags,arr,seeds=zip(*(r[1:] for r in rows if r[0]==f))
        primary=f in C['families']
        if primary:assert len(tags)==C['families'][f]
        t=paired.describe(DEV,np.stack(arr,1),np.stack(seeds),f if primary else None)
        assert not t.zero_sd.any()
        t['family']=f
        t=pd.concat([pd.DataFrame(tags),t],axis=1)
        t['unit']='%' if f in ['percent','F17P'] else np.where(t.axis=='q','rad²/s²','m²/s²')
        if primary:
            s=t[['seed17','seed29','seed43']]
            t['stable']=np.select([(t.sim_lo>0)&(s.min(1)>0),(t.sim_hi<0)&(s.max(1)<0)],[1,-1],0)
            t['seed_sensitive']=s.min(1)*s.max(1)<0
            if f=='F17P':
                for tol in [0,2,5,10]:t[f'below{tol}']=(t.sim_hi<tol)&(s.max(1)<tol)
        out.append(t)
    table=pd.concat(out,ignore_index=True)
    if stage16:table=pd.concat([pd.read_csv(RES/'e15.csv'),table],ignore_index=True)
    if stage17:
        previous=pd.read_csv(RES/'hypotheses.csv',float_precision='round_trip')
        keep=previous[~previous.variant.isin(ADD)]
        assert len(keep[keep.family.str.startswith('F')])==44
        table=pd.concat([keep,table],ignore_index=True)
    table.to_csv(RES/('e15.csv' if early else 'hypotheses.csv'),index=False)
    return table
