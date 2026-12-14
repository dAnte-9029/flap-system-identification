"""Independent reconstruction using explicit flight samples, direct arrays and precision matrices."""
from setup12 import *
from scipy.stats import rankdata


def resamples(n):
    return np.random.default_rng(17).integers(0,n,(10000,n))


def rank_check(pop):
    # Recompute the section 1.3 correlations from the two original tables, not V12 flight means.
    x=pd.read_parquet(V9/'e6'/f'{pop}_windows.parquet').set_index(KEY)
    e=pd.read_parquet(anchored(pop)/'truth.parquet').query("variant=='primary'").set_index(KEY)
    x['P']=e.fixed/(e.fixed+e.between+e.higher+e.remainder)
    q=pd.read_csv(RES/pop/'e12_partial.csv').query("spec=='five' and cost=='log' and metric=='full'")
    worst=0
    for row in q.itertuples():
        sub=x.xs(row.axis,level='axis').copy()
        sub['log']=np.mean([np.log(sub[f'mlp_C1_{s}_n100']/sub[f'{row.network}_C1_{s}_n100']) for s in SEEDS],axis=0)
        parts=[]
        for f,b in sub.groupby(level='flight'):
            values=b[['P','log','slow_range','control_range','frequency_hz','period_cv','motion_rms']]
            parts.append(np.corrcoef(rankdata(values,axis=0).T))
        def partial(grams):
            inv=np.linalg.inv(grams)
            return -inv[...,0,1]/np.sqrt(inv[...,0,0]*inv[...,1,1])
        point=partial(np.mean(parts,axis=0))
        boot=partial(np.stack(parts)[resamples(len(parts))].mean(1))
        worst=max(worst,strict([point,*np.percentile(boot,[2.5,97.5])],[row.estimate,row.lo,row.hi]))
    return worst


def reduction_check(pop):
    d=RES/pop
    table=pd.read_parquet(d/'e12_flight_seed.parquet').reset_index()
    tab=pd.read_csv(d/'reductions.csv')
    worst=0
    for (axis,m),g in tab.groupby(['axis','network']):
        def take(net):
            rows=table[(table.axis==axis)&(table.model==net)]
            return rows.groupby('flight')[TERMS].mean().values
        a,b=take('mlp'),take(m)
        ix=resamples(len(a))
        boot=1-b[ix].mean(1)/a[ix].mean(1)
        boot=np.column_stack([boot,boot[:,1]-boot[:,0]])
        worst=max(worst,strict(g[['lo','hi']],np.quantile(boot,[.025,.975],axis=0).T))
    return worst


def confirm(pop):
    out=RES/pop
    rows=pd.read_csv(out/'primary.csv')
    w=pd.read_parquet(out/'windows.parquet')
    matrix=np.load(LOCAL/pop/'matrix_scores.npy',mmap_mode='r')
    table=pd.read_csv(out/'predictions.csv')
    ix={v:k for k,v in enumerate(table.member)}
    member=pd.read_csv(RES/'models.csv')
    assert np.array_equal(member.member,table.member)
    assert np.array_equal(member.selected_sha256,table.weight)
    e=pd.read_parquet(anchored(pop)/'truth.parquet').query("variant=='primary'").set_index(KEY)
    frac=(e.fixed/e[TERMS[1:]].sum(axis=1)).unstack().reindex(pd.MultiIndex.from_frame(w[['flight','window']]))
    assert not frac.isna().any().any()
    fl=sorted(w.flight.unique())
    assert len(fl)==POPS[pop][0]
    draws=resamples(len(fl))
    worst=0.;critical={}
    for family,part in rows.groupby('family'):
        arrays=[]
        for row in part.itertuples():
            j=AXES.index(row.axis)
            def read(v):
                members=[ix[f'{row.network}_{v}_{seed}'] for seed in SEEDS]
                return matrix[:,j,:,2 if row.axis in ('vN','vE') else 3][:,members]
            u,f,c,z=map(read,['RU','FU','RC','FC'])
            if family=='interaction':raw=(z+u)-(c+f)
            elif family=='direct':raw=(f if row.contrast=='FU-RU' else c)-u
            else:
                assert family=='P_log_high_low'
                raw=np.log(f if row.contrast=='FU' else c)-np.log(u)
            pool=[]
            for flight in fl:
                sel=np.flatnonzero(w.flight.values==flight)
                if family!='P_log_high_low':
                    pool.append(raw[sel].mean(0))
                else:
                    order=rankdata(frac[row.axis].to_numpy()[sel],method='ordinal')
                    k=len(sel)//3
                    pool.append(raw[sel[order>len(sel)-k]].mean(0)-raw[sel[order<=k]].mean(0))
            arrays.append(pool)
        values=np.asarray(arrays)
        x=values.mean(2)
        point=x.mean(1)
        boot=x[:,draws].mean(2)
        sd=boot.std(1,ddof=1)
        assert (sd>0).all()
        c=np.percentile(np.max(np.abs((boot-point[:,None])/sd[:,None]),axis=0),95)
        critical[family]=float(c)
        loo=np.stack([np.delete(x,i,1).mean(1) for i in range(len(fl))])
        comparison=np.column_stack((point,np.percentile(boot,[2.5,97.5],axis=1).T,point-c*sd,point+c*sd,
                                    (x*point[:,None]>0).sum(1),loo.min(0),loo.max(0),values.mean(1)))
        cols=['estimate','lo','hi','sim_lo','sim_hi','same','loo_min','loo_max','seed17','seed29','seed43']
        worst=max(worst,strict(part[cols],comparison))
    assert rows.family.value_counts().to_dict()==CFG['families']
    # Alternative route to Table III: per-seed RMSE from saved window arrays.
    vals=np.stack([matrix[w.flight==f,:,:,0].mean(0) for f in fl]).mean(0)
    saved=pd.read_csv(out/'scores_seed.csv')
    for j,r in enumerate(member.itertuples()):
        s=saved[(saved.network==r.network)&(saved.variant==r.variant)&(saved.seed==r.seed)]
        worst=max(worst,strict(s.set_index('axis').loc[AXES,'rmse'],np.sqrt(vals[:,j])))
    checks=dict(critical=critical,paired_max=worst,partial_max=rank_check(pop),ratio_max=reduction_check(pop),
                members=len(table),families=rows.family.value_counts().to_dict())
    dump(out/'verification.json',checks)
    print(pop,checks)


if __name__=='__main__':
    confirm(sys.argv[1])
