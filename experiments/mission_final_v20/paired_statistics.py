"""Paired seed-average contrasts with nested date/flight bootstrap."""
from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
ABC={'000':'Base','100':'A','010':'B','001':'C','110':'AB','101':'AC','011':'BC','111':'Full'}
def contrasts(split,arms):
    result={}
    if split=='dev':
        for index,module in enumerate('ABC'):
            pairs=[]
            for bits,arm in ABC.items():
                if bits[index]=='1':continue
                nxt=bits[:index]+'1'+bits[index+1:]
                effect={arm:1,ABC[nxt]:-1}
                result[module+'|'+bits]=effect
                pairs.append(effect)
            result['main_'+module]={k:v/4 for e in pairs for k,v in e.items()}
        for i,j in [(0,1),(0,2),(1,2)]:
            for bits in ABC:
                if bits[i]+bits[j]!='00':continue
                labels={}
                for a,b,w in [('0','0',-1),('1','0',1),('0','1',1),('1','1',-1)]:
                    code=list(bits)
                    code[i],code[j]=a,b
                    labels[ABC[''.join(code)]]=w
                result['interaction_'+'ABC'[i]+'ABC'[j]+'|'+bits]=labels
        result['interaction_ABC']={'Base':1,'A':-1,'B':-1,'C':-1,'AB':1,'AC':1,'BC':1,'Full':-1}
    result.update({'Full_vs_'+a:{a:1,'Full':-1} for a in arms if a!='Full'})
    return result

def main():
    data=pd.concat([pd.read_parquet(p) for p in (OUT/'scores').glob('*.parquet')])
    keys=['split','arm','band','seed','date']
    cols=[c for c in data.columns if c not in keys+['fold','flight','windows']]
    days=data.groupby(keys)[cols].mean()
    seeds=days.groupby(keys[:-1]).mean()
    days.to_parquet(OUT/'date_scores.parquet')
    seeds.to_csv(OUT/'seed_scores.csv')
    seeds.groupby(keys[:-2]).mean().to_csv(OUT/'summary.csv')
    seeds.groupby(keys[:-2]).std().to_csv(OUT/'seed_sd.csv')
    result=[]
    for split,f in data.groupby('split'):
        for band,g in f[f.band.isin(['all','20-100','120-200','220-500','520-1000','200','500','1000'])].groupby('band'):
            table=g.groupby(['date','flight','arm'])[cols].mean().unstack('arm')
            dates=table.index.get_level_values(0)
            rng=np.random.default_rng(20261202)
            weights=np.zeros((2000,len(table)))
            groups=[np.flatnonzero(dates==d) for d in sorted(set(dates))]
            for rep in range(2000):
                for group in rng.choice(len(groups),len(groups)):
                    ix=groups[group]
                    draw=rng.choice(ix,len(ix))
                    np.add.at(weights[rep],draw,1/(len(groups)*len(ix)))
            for label,terms in contrasts(split,g.arm.unique()).items():
                delta=sum(w*table.xs(arm,axis=1,level=1) for arm,w in terms.items())
                day=delta.groupby('date').mean()
                ci=np.percentile(weights@delta.to_numpy(),[2.5,97.5],axis=0)
                for j,col in enumerate(delta.columns):
                    result.append((split,band,label,col,day[col].mean(),*ci[:,j],sum(delta[col]>0),len(delta),sum(day[col]>0),len(day)))
    pd.DataFrame(result,columns='split band contrast metric gain lower95 upper95 flights_positive flights dates_positive dates'.split()).to_csv(OUT/'contrasts.csv',index=False)
if __name__=='__main__':main()
