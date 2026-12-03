"""V20 paired date/flight resampling for cell effects and differences of effects."""
import numpy as np
import pandas as pd
from mechanism_v21 import OUT
from inventory import ENC
from analyze_v21 import METRICS

def definitions():
    contrasts={}
    def pair(split,label,a,b):
        contrasts[(split,label)]={a:1,b:-1}
    for e in ENC:
        for old,new in [('C','AC'),('BC','ABC'),('C','BC'),('AC','ABC')]:
            pair('dev',f'{e}:{old}>{new}',f'{e}-{old}',f'{e}-{new}')
        pair('train',f'{e}:BC>ABC',e+'-BC',e+'-ABC')
        contrasts['dev',e+':AxB']={e+'-C':1,e+'-AC':-1,e+'-BC':-1,e+'-ABC':1}
    for split in ['dev','train']:
        for e in ENC[1:]:
            for m in (['C','ABC'] if split=='dev' else ['BC','ABC']):
                pair(split,f'{m}:GRU>{e}','GRU-'+m,e+'-'+m)
            for old,new in ([('C','AC'),('BC','ABC')] if split=='dev' else [('BC','ABC')]):
                contrasts[split,f'Ax{e}:{old}>{new}']={'GRU-'+old:1,'GRU-'+new:-1,e+'-'+old:-1,e+'-'+new:1}
        for v in ['nodense','cap']:
            pair(split,v+'>Full','GRU-ABC-'+v,'GRU-ABC')
    for v in ('origin','velocity','acontext','ctxinit','ctxonly','a100','a300','b100','b200'):
        pair('dev',v+'>Full','GRU-ABC-'+v,'GRU-ABC')
    pair('dev','ctxonly>ctxinit','GRU-ABC-ctxonly','GRU-ABC-ctxinit')
    pair('dev','ctxonly>nodense','GRU-ABC-ctxonly','GRU-ABC-nodense')
    contrasts['dev','dense_x_init']={'GRU-ABC-nodense':1,'GRU-ABC':-1,'GRU-ABC-ctxonly':-1,'GRU-ABC-ctxinit':1}
    for split in ('train','dev'):
        pair(split,'AB>Full','GRU-AB','GRU-ABC')
    return contrasts

def bootstrap(index):
    dates=index.get_level_values('date')
    groups=[np.flatnonzero(dates==d) for d in sorted(set(dates))]
    rng=np.random.default_rng(20261202)
    weights=np.zeros((2000,len(index)))
    for i in range(2000):
        for g in rng.choice(len(groups),len(groups)):
            ix=groups[g]
            np.add.at(weights[i],rng.choice(ix,len(ix)),1/(len(groups)*len(ix)))
    return weights

def summarize():
    from analyze_v21 import V20
    scores=[pd.read_parquet(p) for p in sorted((OUT/'scores').glob('*.parquet'))]
    scores.append(pd.read_parquet(V20/'scores/dev_AB.parquet').assign(arm='GRU-AB'))
    f=pd.concat(scores,ignore_index=True)
    cols=METRICS+['integrated_velocity_error']
    dest=OUT/'tables'
    dest.mkdir(exist_ok=True)
    keys=['split','arm','band','seed','date']
    daily=f.groupby(keys)[cols].mean()
    daily.to_csv(dest/'by_date_seed.csv.gz')
    seeds=daily.groupby(keys[:-1]).mean()
    seeds.to_csv(dest/'by_seed.csv.gz')
    seeds.groupby(keys[:-2]).mean().to_csv(dest/'means.csv')
    rec=[]
    for split,subset in f.groupby('split'):
        expected=(3,5,34) if split=='dev' else (3,12,73)
        complete=[a for a,g in subset.groupby('arm') if (g.seed.nunique(),g.date.nunique(),g.flight.nunique())==expected and len(g)==3*expected[-1]*g.band.nunique()]
        bands=subset[subset.arm.isin(complete)].groupby('band')
        weights=None
        for band,b in bands:
            grids={a:g.set_index(['date','flight','seed'])[cols].sort_index() for a,g in b.groupby('arm')}
            for (s,label),terms in definitions().items():
                if s!=split or not set(terms)<=grids.keys(): continue
                d=sum(w*grids[a] for a,w in terms.items())
                fl=d.groupby(['date','flight']).mean()
                day=fl.groupby('date').mean()
                sd=d.groupby(['seed','date']).mean().groupby('seed').mean()
                if weights is None: weights=bootstrap(fl.index)
                ci=np.percentile(weights@fl.to_numpy(),[2.5,97.5],axis=0)
                rec.extend((split,label,band,c,day[c].mean(),*ci[:,i],int((day[c]>0).sum()),len(day),int((fl[c]>0).sum()),len(fl),int((sd[c]>0).sum()),*sd[c]) for i,c in enumerate(cols))
    pd.DataFrame(rec,columns='split contrast band metric gain lo hi dates_positive dates flights_positive flights seeds_positive seed17 seed23 seed42'.split()).to_csv(dest/'contrasts.csv.gz',index=False)
if __name__=='__main__': summarize()
