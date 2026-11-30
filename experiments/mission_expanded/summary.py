"""Common-support paired estimates, first within flights then equally across dates."""
from data import *
KEY=['arm','model','schedule','step','seed']
MET=AXES+['vN','vE','v_horizontal','v_vec','w_vec','position_vec','position_vs_integrated_velocity']
def raw(kind):
    return pd.concat([pd.read_csv(f) for f in sorted((OUT/'evaluation').glob('*_'+kind+'.csv*'))],ignore_index=True)

def reduce(tab,field,cols,squared):
    idx=KEY+['scope','date','flight',field]
    assert not tab.duplicated(idx).any()
    both=tab.copy()
    both['scope']=np.where(both.scope.isin(['G0','sep7_other','new_mission']),'all_dev_mission','all_dev_stabilized')
    vals=both[idx+['n']].copy()
    vals[cols]=both[cols].pow(2 if squared else 1).mul(both.n,axis=0)
    vals=vals.groupby(idx).sum()
    vals[cols]=vals[cols].div(vals.n,axis=0).pow(.5 if squared else 1)
    flights=pd.concat([tab,vals.reset_index()],ignore_index=True)
    days=flights.groupby(KEY+['scope','date',field],as_index=False)[cols].mean()
    means=[]
    for method,d in [('date_equal',days),('flight_equal',flights)]:
        means.append(d.groupby(KEY+['scope',field],as_index=False)[cols].mean().assign(weighting=method))
    return flights,days,pd.concat(means)

def signature(arm,name,sc,k):return f'{arm}|{name}|{sc}|{k}'
def contrasts(dates,by,cols):
    dates=dates.copy()
    dates['setting']=[signature(*x) for x in dates[['arm','model','schedule','step']].itertuples(index=False,name=None)]
    tab=dates.set_index(['setting','seed','scope','date',by]).sort_index()
    pairs=[]
    def add(label,ref,model):
        a,b=signature(*ref),signature(*model)
        if a in tab.index.get_level_values(0) and b in tab.index.get_level_values(0):pairs.append((label,a,b))
    schedules={'M5':'S2','M6':'S2','AngTanh':'S2','TCN':'S2','Transformer':'S0','Transformerphase':'S0','GRU':'S0'}
    for n,s in schedules.items():
        for k in [3200,4800]:add('expanded_vs_archived',('D0',n,s,3200),('D2',n,'S0',k))
        add('extra_budget',('D2',n,'S0',3200),('D2',n,'S0',4800))
    for n,s in [('M5','S2'),('Transformerphase','S0')]:
        add('coverage_only',('D0',n,s,3200),('D1',n,s,3200))
        for k in [3200,4800]:add('new_stats_weights_clock',('D1',n,s,k),('D2',n,s,k))
    for k in [3200,4800]:
        add('M5_phase',('D2','M5plain','S0',k),('D2','M5','S0',k))
        add('Transformer_phase',('D2','Transformer','S0',k),('D2','Transformerphase','S0',k))
        add('sampler',('D2','M5','S0',k),('balanced','M5','S0',k))
        for n in ('M5','Transformerphase'):add('mixed',('D2',n,'S0',k),('mixed',n,'S0',k))
        for n in ['M5','AngTanh','M6','TCN','GRU']:add('backbone',('D2',n,'S0',k),('D2','Transformerphase','S0',k))
    rows=[]
    for name,a,b in pairs:
        gain=tab.loc[a,cols]-tab.loc[b,cols]
        assert not gain.isna().any().any()
        rows.append(gain.reset_index().assign(comparison=name,reference=a,candidate=b))
    return pd.concat(rows,ignore_index=True)

def main():
    r=rows().query("split=='dev'").copy()
    r['scope']=np.select([r.cohort=='G0',(r.date=='2026-09-07')&(r['mode']==3),r['mode']==3,r.date=='2026-09-07'],
                         ['G0','sep7_other','new_mission','sep7_stabilized'],default='new_stabilized')
    support=r.groupby(['scope','date','flight']).size().sort_index()
    for kind,field,cols,square in [('metrics','horizon',MET,True),('bands','band',['vD','p','q'],False)]:
        inp=raw(kind)
        for _,g in inp.groupby(KEY+[field]):
            pd.testing.assert_series_equal(g.set_index(['scope','date','flight']).n.sort_index(),support,check_names=False)
        flights,days,avg=reduce(inp,field,cols,square)
        for level,t in [('flight',flights),('date',days),('seed',avg)]:t.to_csv(OUT/f'{kind}_{level}.csv.gz',index=False)
        agg=avg.groupby([k for k in KEY if k!='seed']+['weighting','scope',field],as_index=False)[cols].mean()
        agg.to_csv(OUT/f'{kind}_summary.csv.gz',index=False)
        pairs=contrasts(days,field,cols)
        pairs.to_csv(OUT/f'{kind}_paired_date_seed.csv.gz',index=False)
        ids=['comparison','reference','candidate','scope',field]
        da=pairs.groupby(ids+['date'])[cols].mean().reset_index()
        allrows=[]
        for key,g in da.groupby(ids):
            for col in cols:
                allrows.append(dict(zip(ids,key),metric=col,gain=g[col].mean(),wins=(g[col]>0).sum(),dates=len(g),minimum=g[col].min(),maximum=g[col].max()))
        pd.DataFrame(allrows).to_csv(OUT/f'{kind}_contrasts.csv.gz',index=False)
    raw('cost').to_csv(OUT/'inference_cost.csv',index=False)
    logs=pd.concat([pd.read_csv(f) for f in (HERE/'logs').glob('*.csv')],ignore_index=True)
    logs.to_csv(OUT/'training_curves.csv.gz',index=False)
    for name in ['mission','mixed']:
        fr=pd.read_csv(OUT/'clock_scores.csv.gz')
        if name=='mission':fr=fr[fr['mode']==3]
        fr=fr[fr.split=='dev'].copy();fr['scope']=np.where(fr.date=='2026-09-07','original_date','new_dates')
        fr.groupby(['scope','mode','date','clock']).mean(numeric_only=True).drop(columns='n').groupby(['scope','mode','clock']).mean().to_csv(OUT/f'clock_{name}_date_equal.csv')
if __name__=='__main__':main()
