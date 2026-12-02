from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
data=pd.read_parquet(root/'transition_flights.parquet')
rows=[]
cols=['closure_roll','closure_pitch','speed','rate','position']
for (split,band),f in data[data.band.isin(['220','240','260','280','300','220-500','all'])].groupby(['split','band']):
    means=f.groupby(['arm','date','flight'])[cols].mean()
    delta=means.loc['V19']-means.loc['smoothstep']
    groups=[g.to_numpy() for _,g in delta.groupby('date')]
    rng=np.random.default_rng(20261202)
    boot=np.zeros((2000,len(cols)))
    for j in range(2000):
        for i in rng.integers(len(groups),size=len(groups)):
            group=groups[i]
            boot[j]+=group[rng.integers(len(group),size=len(group))].mean(0)/len(groups)
    for k,name in enumerate(cols):
        rows.append((split,band,name,delta.groupby('date').mean()[name].mean(),*np.percentile(boot[:,k],[2.5,97.5])))
pd.DataFrame(rows,columns='split band metric gain lower95 upper95'.split()).to_csv(root/'transition_ci.csv',index=False)
