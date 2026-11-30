"""Compute shared-support paired scores and apply the preregistered continuation rule."""
from phase_tcn import *
import argparse
import json
from support import HORIZONS

KEY=['arm','model','schedule','step','seed']
SCOPES=['new_mission','sep7_other','G0']
MET=AXES+['vN','vE','v_horizontal','v_vec','w_vec','position_vec','position_vs_integrated_velocity']

def collect(kind):
    files=sorted(RESULT.glob(f'*_[0-9]*_{kind}.csv.gz'))
    raw=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    arch=pd.read_csv(V10/'results'/f'{kind}_flight.csv.gz')
    arch=arch[arch.scope.isin(SCOPES)&(arch.step.isin([3200,4800]))&
        ((arch.arm.eq('D2')&arch.schedule.eq('S0')&~arch.model.eq('M5plain'))|
         (arch.arm.eq('D1')&arch.model.isin(['M5','Transformerphase']))|
         (arch.model.eq('M5')&((arch.arm.eq('balanced'))|(arch.arm.eq('D2')&arch.schedule.eq('S2')))))].copy()
    arch.model=arch.model.mask(arch.model.eq('Transformerphase'),arch.arm.map({'D1':'TransformerD1','D2':'TransformerD2'}))
    for arm,sc,label in [('balanced','S0','M5_balanced'),('D1','S2','M5_D1_S2'),('D2','S2','M5_D2_S2')]:
        arch.loc[(arch.arm==arm)&(arch.schedule==sc)&(arch.model=='M5'),'model']=label
    ix=KEY+['scope','date','flight','horizon' if kind=='metrics' else 'band']
    joined=raw.merge(arch,on=ix,suffixes=('','_arch'))
    cols=MET if kind=='metrics' else ['vD','p','q']
    for c in cols:
        if len(joined):assert (joined[c]-joined[c+'_arch']).abs().max()<5e-5
    return pd.concat([arch,raw]).drop_duplicates(ix,keep='last')

def aggregate(kind,write=True):
    f=collect(kind)
    field='horizon' if kind=='metrics' else 'band'
    cols=MET if kind=='metrics' else ['vD','p','q']
    roster=data.rows().query("split=='dev' and mode==3").copy()
    roster['scope']=scope(roster)
    support=roster.groupby(['scope','date','flight']).size().sort_index()
    for _,g in f.groupby(KEY+[field]):
        assert g.set_index(['scope','date','flight']).n.sort_index().equals(support)
    keys=KEY+['scope',field]
    day=f.groupby(keys+['date'])[cols].mean().reset_index()
    sd=pd.concat([t.groupby(keys)[cols].mean().reset_index().assign(weighting=w)
                  for t,w in [(f,'flight_equal'),(day,'date_equal')]])
    mean=sd.groupby([k for k in keys if k!='seed']+['weighting'])[cols].mean().reset_index()
    if write:
        for name,t in [('flight',f),('date_seed',day),('seed',sd),('summary',mean)]:
            t.to_csv(RESULT/f'{kind}_{name}.csv.gz',index=False)
        pairs=[]
        for k,g in day.groupby('step'):
            comp=[('P0',p) for p in VARIANTS[1:]]+[(p,'P1') for p in ('P2','P3','P4')]+[
                  ('TransformerD1',p) for p in VARIANTS]+[('TransformerD2',p) for p in VARIANTS]
            for a,b in comp:
                if not {a,b}<=set(g.model):continue
                def part(n):return g[g.model==n].set_index(['seed','scope',field,'date'])[cols]
                pairs.append((part(a)-part(b)).reset_index().assign(step=k,reference=a,candidate=b))
        for model,g in day.groupby('model'):
            if 8000 not in set(g.step):continue
            def by_budget(k):return g[g.step==k].set_index(['seed','scope',field,'date'])[cols]
            pairs.append((by_budget(4800)-by_budget(8000)).reset_index().assign(step=8000,reference=model+'_4800',candidate=model))
        if pairs:pd.concat(pairs).to_csv(RESULT/f'{kind}_paired.csv.gz',index=False)
    return day,mean

def gate(day):
    d=day.query("scope=='new_mission' and step==4800 and horizon=='wave'")
    cols=['v_vec','w_vec','vD','q']
    def section(name):return d[d.model==name].set_index(['seed','date'])[cols]
    gain=section('P0')-section('P1')
    assert gain.shape==(15,4) and not gain.isna().any().any()
    t=pd.DataFrame(dict(gain=gain.mean(),dates=(gain.groupby('date').mean()>0).sum(),
                        seeds=(gain.groupby('seed').mean()>0).sum()))
    t.to_csv(RESULT/'gate.csv')
    return bool(((t.gain>0)&(t.dates>=4)&(t.seeds>=2)).any())

if __name__=='__main__':
    import sys
    stage=sys.argv[1]
    day,mean=aggregate('metrics',stage=='final')
    passed=gate(day)
    if stage=='gate':
        print('P2 P3 P4' if passed else 'stop')
    elif stage=='select':
        variants=VARIANTS if passed else VARIANTS[:2]
        t=mean.query("scope=='new_mission' and step==4800 and horizon=='wave' and weighting=='date_equal'").set_index('model').loc[list(variants)]
        chosen=t[t.w_vec<=1.01*t.w_vec.min()].v_vec.idxmin()
        (RESULT/'selection.json').write_text(json.dumps(dict(selected=chosen,harmonics_gate=passed,
                   development_dates=5,budget=8000,external=['TransformerD2','TransformerD1']),indent=2)+'\n')
        print(chosen)
    else:aggregate('bands')
