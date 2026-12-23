from science import *

def save(d,name):
    d.to_csv(HERE/(name+'.csv'),float_format='%.10g')

def stats(partial=False):
    def load(name):
        return pd.concat([pd.read_csv(LOCAL/(name+str(i)+'.csv')) for i in ([1] if partial else [0,1])],ignore_index=True)
    d=load('daily')
    save(d.set_index(keys+['band']),'daily')
    byday=d.groupby(['model','band','date'])[cols].mean()
    save(byday.groupby(level=[0,1]).mean(),'scores')
    energy=load('energy')
    save(energy.set_index(keys+['axis']),'energy_days')
    avg=energy.groupby(['model','axis'])[terms].mean()
    avg['fraction']=avg.mean2/avg.M
    save(avg,'energy')
    save(load('projection').groupby(['model','speed_bin']).mean(numeric_only=True).drop(columns=['seed','fold']),'projection')
    if partial:
        save(d.groupby(['model','seed','band'])[cols].mean(),'seeds')
        save(d.groupby(['fold','seed','band'])[cols].mean(),'fold_scores')
        raw=pd.read_csv(LOCAL/'samples.csv')
        assert len(raw)==1
        raw.assign(period='preflight',binding_verified=False,steps=0).to_csv(HERE/'performance.csv',index=False)
        return
    mix=pd.read_csv(LOCAL/'mix0.csv')
    save(mix.groupby(['model','seed','axis'])[['gain','mean_gain','centered_gain','identity','float32_diff']].mean(),'mix')
    save(d[d.band.isin(['near','220-500','520-1000','1000','760-1000'])].groupby(['model','seed','band'])[cols].mean(),'seeds')
    draws=np.random.default_rng(170042).integers(12,size=(4000,12))
    records=[]
    detail=[]
    for ref in ['wide','B4']:
        for band in bands:
            frame=d[(d.band==band)&d.model.isin(['far',ref])].set_index(keys)
            a=frame.loc['far',cols].sort_index()
            b=frame.loc[ref,cols].sort_index()
            assert a.index.equals(b.index) and len(a)==36
            delta=a-b
            x=delta.groupby('date').mean()
            y=b.groupby('date').mean()
            assert len(x)==12
            keep=x.columns[x.notna().all()]
            boot=x[keep].to_numpy()[draws].mean(1)
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            for col,l,h in zip(keep,lo,hi):
                change=x[col].mean()
                records.append((ref,band,col,y[col].mean(),change,100*change/y[col].mean(),l,h,(x[col]<0).sum()))
            if band in ('near','220-500','520-1000','1000'):
                for level,values in [('date',x),('seed',delta.groupby('seed').mean()),('fold',delta.groupby('fold').mean()),('omit',(x.sum()-x)/11)]:
                    for idx,row in values.iterrows():detail.append((ref,band,level,idx,*row))
    pd.DataFrame(records,columns='reference band metric base delta pct lower upper better_days'.split()).to_csv(HERE/'paired.csv',index=False,float_format='%.10g')
    pd.DataFrame(detail,columns=['reference','band','level','id',*cols]).to_csv(HERE/'detail.csv',index=False,float_format='%.10g')

def performance():
    m=pd.DataFrame([json.loads((LOCAL/f'{s}_{f}.json').read_text()) for f,s in jobs]).sort_values('start')
    assert m.steps.sum()==72000 and m.sample_match.all()
    m.to_csv(HERE/'members.csv',index=False)
    replay=pd.concat([pd.read_csv(LOCAL/f'replay{i}.csv') for i in range(2)])
    replay.to_csv(HERE/'replay.csv',index=False)
    raw=pd.read_csv(LOCAL/'samples.csv')
    times=json.loads((LOCAL/'times.json').read_text())
    a,b=m.train_start.min(),m.train_end.max()
    cuts=sorted([0,times['total'],*m.train_start,*m.train_end])
    lines=[]
    for l,h in zip(cuts,cuts[1:]):
        active=m[(m.train_start<=l)&(m.train_end>l)]
        lines.append((l,h,h-l,*[(active.card==i).sum() for i in range(2)]))
    table=pd.DataFrame(lines,columns=['start','end','seconds','card0','card1'])
    table.to_csv(HERE/'timeline.csv',index=False)
    times.update(train_wall=b-a,steps_s=72000/(b-a),both_fraction=table.loc[(table.card0+table.card1)==2,'seconds'].sum()/(b-a),
                 tail=b-m.groupby('card').train_end.max().min(),replay_wall=replay.end.max()-replay.start.min(),
                 prediction_sum=m.prediction_s.sum(),reduction=times['total']-times['reduction_start'],
                 peak_RSS=raw.rss_GiB.max(),mean_CPU=raw.cpu.mean(),peak_CPU=raw.cpu.max())
    pd.Series(times).to_csv(HERE/'timing.csv',header=['value'])
    rows=[]
    for card,g in raw.groupby('card'):
        for phase,z in [('all',g),('training',g[(g.time>=a)&(g.time<b)])]:
            for c in ['util','MiB','W','cpu','rss_GiB']:
                v=z[c].dropna()
                rows.append((card,phase,c,len(v),v.mean(),*v.quantile([.1,.5,.9]),v.max(),(v<20).mean() if c=='util' else np.nan))
    pd.DataFrame(rows,columns='card period metric n mean p10 p50 p90 peak under20'.split()).to_csv(HERE/'performance.csv',index=False,float_format='%.7g')

if __name__=='__main__':
    if (LOCAL/'times.json').exists():
        performance()
        stats()
    else:
        stats(partial=True)
