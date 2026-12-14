"""Build the joint evidence table and verify the release without loading any new projections."""
from setup12 import *
import re, subprocess


def evidence():
    parts=[]
    for pop in POPS:
        d=RES/pop
        tab=pd.read_csv(d/'primary.csv')
        tab['hypothesis']=tab.contrast.map({'FU-RU':'H13','RC-RU':'H14','FU':'H13 × P','RC':'H14 × P','interaction':'H13 × H14'})
        tab['source']='primary.csv'
        sig=pd.read_csv(d/'signal_pairs.csv').query("metric in ['P','raw_r2','stability','fixed_rms']")
        sig=sig.assign(hypothesis='E12 signal',source='signal_pairs.csv',contrast=sig.axis+'-'+sig.other,family='exploratory',network='truth')
        corr=pd.read_csv(d/'e12_partial.csv').query("metric=='full' and spec=='five' and cost=='log'")
        corr=corr.assign(hypothesis='E12 P',source='e12_partial.csv',family='exploratory',contrast='MLP/RU')
        frame=pd.concat([tab,sig,corr],ignore_index=True)
        frame['population']=pop
        lo=frame.sim_lo.fillna(frame.lo)
        hi=frame.sim_hi.fillna(frame.hi)
        frame['interval_direction']=np.select([lo>0,hi<0],['positive','negative'],'unresolved')
        for s in SEEDS:frame[f'reversal_{s}']=frame[f'seed{s}']*frame.estimate<0
        frame.loc[frame.network=='truth',[f'reversal_{s}' for s in SEEDS]]=None
        parts.append(frame)
    df=pd.concat(parts,ignore_index=True)
    k=['hypothesis','network','axis','contrast','metric']
    other=df.pivot(index=k,columns='population',values='estimate')
    df=df.join((other[DEV]*other[HIST]<0).rename('across_population_reversal'),on=k)
    df.to_csv(RES/'hypotheses.csv',index=False)


def verify():
    from evaluate12 import signatures
    assert signatures()==json.loads((RES/'freeze.json').read_text())
    models=pd.read_csv(RES/'models.csv')
    curves=pd.read_csv(RES/'curves.csv')
    assert len(models)==27 and models.new.sum()==18 and (models.updates==5904).all()
    assert curves.groupby('member').size().eq(144).all()
    for row in models.itertuples():
        if row.new:
            for tag in ['selected','last']:
                assert digest(HERE/getattr(row,tag+'_path'))==getattr(row,tag+'_sha256')
        c=curves[curves.member==row.member]
        assert row.selected_epoch==c.validation.argmin()+1
        strict(row.selected_loss,c.validation.min())
    checks={}
    for pop in POPS:
        d=RES/pop
        for fname in ['matrix','projection','verification','e12','native']:
            info=json.loads((d/(fname+'.json')).read_text())
            for key,value in info.items():
                if isinstance(value,float):assert value<=TOL['identity'],(fname,key,value)
            checks.setdefault(pop,{})[fname]=info
        tab=pd.read_csv(d/'predictions.csv')
        assert tab.member.tolist()==models.member.tolist()
        for row in tab[models.new].itertuples():assert digest(HERE/row.path)==row.sha256
        df=pd.read_parquet(d/'e14_flight_seed.parquet')
        assert len(df)==POPS[pop][0]*27*6 and not df.duplicated(['flight','member','axis']).any()
        assert set(df.axis)==set(AXES) and set(df.seed)==set(SEEDS)
        assert np.isfinite(df[METRICS+['full']].values).all()
        h=pd.read_parquet(d/'e14_harmonics_flight.parquet')
        assert len(h)==len(df)*3 and not h.duplicated(['flight','member','axis','order']).any()
        strict(h.complex_mse,h.phase_weighted+h.amplitude_sq)
        strict(df.total,df[TERMS+CROSS].sum(1))
        primary=pd.read_csv(d/'primary.csv')
        assert primary.family.value_counts().to_dict()==CFG['families']
        assert primary[['sim_lo','sim_hi','estimate','same','loo_min','loo_max']].notna().all().all()
        assert not pd.read_csv(d/'e14_conditioning.csv').zero_sd.any()
    for name,n in [('motion',48),('mechanisms',32)]:
        pdf=HERE/'paper'/(name+'.pdf')
        assert len(subprocess.check_output(['pdfimages','-list',pdf],text=True).splitlines())==2
        assert len(pd.read_csv(pdf.with_suffix('.csv')))==n
    for file in [HERE/'report_zh.md',HERE/'program.md',RES/'development.md']:
        for link in re.findall(r'\]\(([^)]+)\)',file.read_text()):
            assert (file.parent/link).exists(),(file,link)
    status=subprocess.check_output(['git','status','--porcelain','-uall'],cwd=ROOT,text=True)
    assert all(x[3:].startswith('experiments/periodic_architecture_v12/') for x in status.splitlines())
    manifest={rel(p):digest(p) for pop in POPS for p in (LOCAL/pop).glob('*')
              if p.suffix in ('.parquet','.npy') and not p.with_suffix('.sha256').exists()}
    checks.update(models=len(models),new=int(models.new.sum()),total_updates=int(models.loc[models.new,'updates'].sum()),
                  cache=manifest,revision=CFG['revision'],vector_pdfs=2,
                  selected_and_last_replay_max=float(max((models[tag+'_loss']-models[tag+'_replay']).abs().max()
                                                     for tag in ['selected','last'])))
    dump(RES/'verification.json',checks)
    print('Verified',checks['models'],'models,',checks['new'],'trained,',checks['total_updates'],'retained updates, 2 vector PDFs, V12 paths only')


if __name__=='__main__':
    if sys.argv[1]=='evidence':evidence()
    elif sys.argv[1]=='verify':verify()
    else:raise ValueError(sys.argv)
