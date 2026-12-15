from analysis13 import *
from diagnostics13 import harmonics,inspect_reads
import independent13
import subprocess

def group(g,stage='E16'):
    jobs=pd.read_csv(RES/'matrix.csv')
    return jobs[(jobs.stage==stage)&(jobs.gpu==g)].member.tolist()

def paths():
    return group(0)+group(1)

def inventory(stage='E16'):
    rows=[]
    for g in [0,1]:
        initial=pd.read_csv(RES/f'initial{g}.csv').set_index('id')
        for uid in group(g,stage):
            folder=LOCAL/uid
            info=json.loads((folder/'done.json').read_text())
            assert info['member']==uid and info['updates']==5904 and info['gpu'] in (0,1)
            identity=initial.loc[uid]
            assert info['initial']==identity.initial and info['order']==identity.order
            assert info['parameters']==identity.parameters
            assert str(torch.cuda.get_device_properties(info['gpu']).uuid)==info['uuid']
            for k,file in [('best','best.pt'),('last','last.pt'),('path','path.npy')]:
                assert digest(folder/file)==info[k+'_sha']
            curve=pd.read_csv(RES/(uid+'.csv'))
            assert curve.batch.tolist()==initial.loc[uid,'epochs'].split()
            strict(curve.lr,[study.rate(i) for i in range(1,145)])
            strict(curve.updates,np.arange(1,145)*41)
            assert info['best_epoch']==curve.validation.argmin()+1
            for k in ['best','last']:
                strict(curve.validation.iloc[info[k+'_epoch']-1],info[k+'_loss'])
                np.testing.assert_allclose(info[k+'_replay'],info[k+'_loss'],atol=2e-5,rtol=.0005)
            rows.append(info)
    assert sorted(t['member'] for t in rows)==sorted(group(0,stage)+group(1,stage)) and len(rows)==18
    return pd.DataFrame(rows)

def samples(names):
    return np.stack([np.load(LOCAL/u/'path.npy',mmap_mode='r') for u in names],2)

def score16():
    inventory().to_csv(RES/'models.csv',index=False)
    n=inputs.archives.population(DEV)[0]
    ids=pd.read_parquet(RES/DEV/'windows.parquet')
    a,b=group(0),group(1)
    assert len(a)==len(b)==9
    previous=pd.read_csv(RES/'matrix.csv')
    partial=previous[(previous.gpu==1)&(previous.stage!='E15')].member.tolist()
    assert partial[:9]==b
    if not (LOCAL/DEV/'partial_scores.npy').exists():
        # Fresh reproduction using only E16 members
        partial=b
        projection.score(DEV,n,ids,samples(b),'partial')
    x=samples(a)
    _,_,checks=projection.score(DEV,n,ids,x,'new')
    for label in ['new','partial']:
        pd.testing.assert_frame_equal(*[pd.read_parquet(LOCAL/DEV/(p+'_keys.parquet')) for p in ['old',label]])
    dump(RES/'projection.json',checks)
    first=aggregate('partial',partial)
    df=pd.concat([pd.read_parquet(RES/'e15.parquet'),first[first.network.isin(LEAD)],aggregate('new',a)],ignore_index=True)
    assert len(df)==51*27*6 and not df.duplicated(K).any()
    df.to_parquet(RES/'flight_seed.parquet',index=False)
    full(df).to_csv(RES/'full.csv')
    components(df).to_csv(D/'paper/components.csv')
    df.groupby(K[1:])[COL].mean().to_csv(RES/'scores_seed.csv')
    t=contrasts(df,stage16=True)
    gaps(df,t)
    print(t.query("family in ['F16','F16I']")[['network','variant','axis','family','estimate','sim_lo','sim_hi','stable','seed_sensitive']].to_string(index=False),flush=True)
    oldnames=[]
    for uid in json.loads((RES/DEV/'native.json').read_text())['members']:
        m,_,seed,_=uid.split('_')
        oldnames.append(m+'_'+('RU' if m in R else 'MLP' if m=='mlp' else 'Full')+'_'+seed)
    h=pd.concat([harmonics('old',oldnames),harmonics('new',a),harmonics('partial',b)],ignore_index=True)
    h.to_parquet(RES/'harmonics_flight.parquet',index=False)
    h.groupby(['member','axis']).mean(numeric_only=True).to_csv(RES/'harmonics_seed.csv')
    h[['network','variant','seed']]=h.member.str.split('_',expand=True)
    h.groupby(['network','variant','axis']).mean(numeric_only=True).to_csv(RES/'harmonics.csv')
    inspect_reads([0] if (LOCAL/'read_steps.parquet').exists() else (0,1))

def gaps(df,t):
    avg=df.groupby(['network','variant','axis'])[COL].mean()
    changes=[]
    for r in t.query("family!='percent' and family!='F17P'").itertuples():
        for axis in AXES:
            def lookup(m,v):return avg.loc[(m,v,axis)]
            d=lookup(r.network,r.variant)-lookup(r.base,r.reference)
            if r.family=='F16I':d+=2*lookup(r.network,'Full')-lookup(r.network,'PoolH')-lookup(r.network,'PoolR')
            strict(d.total,d[TERMS+CROSS].sum())
            changes.append(dict(network=r.network,variant=r.variant,base=r.base,reference=r.reference,
                                family=r.family,axis=axis,**d.to_dict()))
    pd.DataFrame(changes).drop_duplicates().to_csv(RES/'signed.csv',index=False)
    w=paired.weights(DEV)[0]
    out=[]
    for r in t.query("family=='F15'").itertuples():
        def boot(m,v):
            g=df[(df.network==m)&(df.variant==v)&(df.axis==r.axis)]
            return w@g.groupby('flight')[r.term].mean().loc[F].values
        lead=boot(r.network,'Full')
        gap=boot(r.base,r.reference)-lead
        strict(gap[0],-r.estimate)
        for v in POOL:
            cost=boot(r.network,v)-lead
            row=dict(network=r.network,base=r.base,axis=r.axis,variant=v,G=gap[0],D=cost[0],remaining=gap[0]-cost[0])
            if r.stable==-1 and gap[-10000:].min()>0:
                row['ratio']=cost[0]/gap[0]
                row['lo'],row['hi']=np.quantile(cost[-10000:]/gap[-10000:],[.025,.975])
            out.append(row)
    pd.DataFrame(out).to_csv(RES/'gaps.csv',index=False)

def verify16():
    n=inputs.archives.population(DEV)[0]
    checks=dict(bootstrap=independent13.bootstrap(stage16=True),
                new=independent13.sample('new',samples(group(0)),n))
    df=pd.read_parquet(RES/'flight_seed.parquet')
    checks['closure']=strict(df.total,df[TERMS+CROSS].sum(1))
    h=pd.read_parquet(RES/'harmonics_flight.parquet')
    checks['polar']=strict(h.complex_mse,h.radial+h.phase_weighted)
    table=pd.read_csv(RES/'hypotheses.csv')
    cases=table[table.family.str.startswith('F')]
    families={k:C['families'][k] for k in ['F15','F16','F16I']}
    assert cases.groupby('family').size().to_dict()==families
    assert len(cases)==44 and not cases.zero_sd.any()
    result=dict(checks=checks,E16=18,E17_completed_paused=9,updates=27*5904,reuse=15,seeds=SEEDS,
        population=DEV,limitations='Development selection, fixed seeds, no control or causal inference',
        missing_E16=[],F17='paused, incomplete',zero_denominators=[],zero_variance=[],families=families,
        evidence=json.loads(cases.to_json(orient='records',double_precision=15)),
        cache={rel(p):digest(p) for p in sorted((LOCAL/DEV).glob('*')) if p.is_file()})
    dump(RES/'verification.json',result)
    print(checks)


def branch_changes(df,table):
    """Keep signed closure and residual gaps distinct from the primary tests."""
    means=df.groupby(['network','variant','axis'])[COL].mean()
    rows=[]
    for m,ref,axis in itertools.product(R,['Mean','Current','RU'],AXES):
        d=means.loc[m,'Separate',axis]-means.loc[m,ref,axis]
        strict(d.total,d[TERMS+CROSS].sum())
        rows.append(dict(network=m,variant='Separate',base=m,reference=ref,
                         family='F17',axis=axis,**d.to_dict()))
    prev=pd.read_csv(RES/'signed.csv',float_precision='round_trip')
    pd.concat([prev[prev.family!='F17'],pd.DataFrame(rows)],ignore_index=True).to_csv(RES/'signed.csv',index=False)
    gaps=[]
    for m,n,(a,c) in itertools.product(R,LEAD,PRIMARY.items()):
        orig=means.loc[(m,'RU',a),c]
        candidate=means.loc[(m,'Separate',a),c]
        target=means.loc[(n,'Full',a),c]
        gaps.append(dict(network=m,lead=n,axis=a,RU=orig,Separate=candidate,Full=target,
                         recovered=orig-candidate,remaining=candidate-target))
    pd.DataFrame(gaps).to_csv(RES/'recovery.csv',index=False)
    decisions=[]
    for m,a in itertools.product(R,PRIMARY):
        f=table[(table.network==m)&(table.axis==a)&(table.family=='F17')].set_index('reference')
        assert set(f.index)=={'Mean','Current','RU'}
        joint=(f.stable==-1).all()
        pool=table.query("family=='F16' and variant=='PoolR' and axis==@a")
        assert set(pool.network)==set(LEAD)
        common=(pool.stable==1).all()
        decisions.append(dict(network=m,axis=a,beats_all=joint,common_PoolR=common,bidirectional=joint and common))
    pd.DataFrame(decisions).to_csv(RES/'bidirectional.csv',index=False)


def score17():
    new=inventory('E17')
    prev=pd.read_csv(RES/'models.csv',float_precision='round_trip')
    previous=prev[prev.member.isin(paths())]
    assert len(previous)==18
    models=pd.concat([previous,new],ignore_index=True)
    assert models.member.nunique()==36 and models.updates.sum()==212544
    models.to_csv(RES/'models.csv',index=False)
    n=inputs.archives.population(DEV)[0]
    ids=pd.read_parquet(RES/DEV/'windows.parquet')
    a,b=group(0,'E17'),group(1,'E17')
    assert len(a)==len(b)==9
    # The earlier partial projection has E16 in columns 0:9, E17 in 9:18.
    partial=np.load(LOCAL/DEV/'partial_scores.npy',mmap_mode='r')
    if partial.shape[2]==18:
        cohort=pd.read_csv(RES/'matrix.csv').query("gpu==1 and stage!='E15'")
        assert cohort.member.tolist()==group(1)+b
        label,offset='partial',9
        expected=json.loads((RES/'verification.json').read_text())['cache']
        for suffix in ['scores.npy','coeff.npy','keys.parquet']:
            file=LOCAL/DEV/('partial_'+suffix)
            assert digest(file)==expected[rel(file)]
    else:
        label,offset='prior17',0
        projection.score(DEV,n,ids,samples(b),label)
    _,_,checks=projection.score(DEV,n,ids,samples(a),'e17')
    original=pd.read_parquet(LOCAL/DEV/'old_keys.parquet')
    for key in [label,'e17']:
        pd.testing.assert_frame_equal(pd.read_parquet(LOCAL/DEV/(key+'_keys.parquet')),original)
    dump(RES/'projection17.json',dict(**checks,new_members=a,prior_members=b,prior_label=label,offset=offset))
    prior=pd.read_parquet(RES/'flight_seed.parquet')
    df=pd.concat([prior[~prior.variant.isin(ADD)],aggregate(label,b,offset),aggregate('e17',a)],ignore_index=True)
    assert len(df)==69*27*6 and not df.duplicated(K).any()
    assert np.isfinite(df[COL]).all().all()
    df.to_parquet(RES/'flight_seed.parquet',index=False)
    full(df).to_csv(RES/'full.csv')
    components(df).to_csv(D/'paper/components.csv')
    df.groupby(K[1:])[COL].mean().to_csv(RES/'scores_seed.csv')
    t=contrasts(df,stage17=True)
    branch_changes(df,t)
    h=pd.read_parquet(RES/'harmonics_flight.parquet')
    h=pd.concat([h[~h.member.isin(a+b)],harmonics('e17',a),harmonics(label,b,offset)],ignore_index=True)
    assert len(h)==51*27*2 and not h.duplicated(['member','flight','axis']).any()
    h.to_parquet(RES/'harmonics_flight.parquet',index=False)
    h.groupby(['member','axis']).mean(numeric_only=True).to_csv(RES/'harmonics_seed.csv')
    h[['network','variant','seed']]=h.member.str.split('_',expand=True)
    h.groupby(['network','variant','axis']).mean(numeric_only=True).to_csv(RES/'harmonics.csv')
    print(t.query("family in ['F17','F17P']")[['network','reference','axis','family','estimate','sim_lo','sim_hi','stable','seed_sensitive','below5']].to_string(index=False))


def verify17():
    old=json.loads((RES/'verification.json').read_text())
    checks=old['checks']
    checks.update(bootstrap17=independent13.bootstrap(stage17=True),
                  projection17=independent13.sample('e17',samples(group(0,'E17')),inputs.archives.population(DEV)[0]))
    df=pd.read_parquet(RES/'flight_seed.parquet')
    checks['closure_all']=strict(df.total,df[TERMS+CROSS].sum(1))
    h=pd.read_parquet(RES/'harmonics_flight.parquet')
    checks['polar_all']=strict(h.complex_mse,h.radial+h.phase_weighted)
    table=pd.read_csv(RES/'hypotheses.csv')
    cases=table[table.family.str.startswith('F')]
    assert cases.groupby('family').size().to_dict()==C['families']
    assert len(cases)==72 and not cases.zero_sd.any()
    for r in cases.query("family=='F17P'").itertuples():
        for threshold in [0,2,5,10]:
            assert getattr(r,f'below{threshold}')==(max(r.sim_hi,r.seed17,r.seed29,r.seed43)<threshold)
    models=pd.read_csv(RES/'models.csv')
    assert models.updates.sum()==212544 and len(models)==36
    cache=old['cache']
    for f in (LOCAL/DEV).glob('*17_*'):
        cache[rel(f)]=digest(f)
    result=dict(checks=checks,E16=18,E17=18,updates=int(models.updates.sum()),reuse=15,seeds=SEEDS,
        population=DEV,limitations=old['limitations'],missing=[],zero_denominators=[],zero_variance=[],
        families=C['families'],evidence=json.loads(cases.to_json(orient='records',double_precision=15)),
        cache=cache,previous='298893434db97dc58e32c6803feaca5c48af788e')
    dump(RES/'verification.json',result)
    print(checks)


def run(task):
    if task=='score16':score16()
    elif task=='verify16':verify16()
    elif task=='score':score17()
    elif task=='verify':verify17()
    elif task in ('figures','figures16'):
        subprocess.run([sys.executable,'paper/plot.py','--e16' if task=='figures16' else '--e17'],check=True)
    elif task=='review':
        for p,sha in json.loads((RES/'release.json').read_text()).items():assert digest(D/p)==sha,p
        print('release OK')
    elif task=='release':
        files=[p for directory in (RES,D/'paper',D/'logs',D/'frozen') for p in directory.glob('**/*')
               if p.is_file() and p.name!='release.json' and '__pycache__' not in p.parts]
        dump(RES/'release.json',{str(p.relative_to(D)):digest(p) for p in sorted(files+list(D.glob('*.py'))+list(D.glob('*.md'))+list(D.glob('*.sh'))+[D/'research.yaml'])})
    else:raise ValueError(task)
