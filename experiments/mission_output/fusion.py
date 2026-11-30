"""Convex two-expert fusion learned exclusively from held-out training dates."""
from metrics import *

def main():
    tr=roster('train')
    # The inherited D1 clock used the historical 6 September training flights.
    tr=tr[tr.date!='2026-09-06']
    ix=tr.index.to_numpy()
    a=array('oof_P0')[ix]
    d=array('oof_TransformerD1')[ix]-a
    target=array('train_y')[ix,26:]-a
    w=(1/(tr.groupby(['date','flight']).idx.transform('size')*tr.groupby('date').flight.transform('nunique'))).to_numpy()
    w=w/w.sum()
    cross=w@(d*target).mean(1)
    energy=w@(d*d).mean(1)
    scale=w@(target**2).mean(1)
    axis=np.clip(cross/energy,0,1)
    fixed=np.clip((cross/scale).sum()/(energy/scale).sum(),0,1)
    pd.DataFrame(dict(axis=AXES,D1_axis=axis,D1_fixed=fixed)).to_csv(RESULT/'fusion_weights.csv',index=False)
    dev=roster('dev').query("scope=='new_mission'")
    ix=dev.index.to_numpy();rows=[]
    for seed in SEEDS:
        a=array(f'dev_P0_{seed}')[ix]
        delta=array(f'dev_TransformerD1_{seed}')[ix]-a
        for name,v in [('fixed',fixed),('axis',axis)]:
            rows+=score(a+v*delta,'dev',dev,'fusion_'+name,seed)
    df=pd.DataFrame(rows);df.to_csv(RESULT/'fusion_flight.csv.gz',index=False)
    for k,v in zip(('days','summary'),summaries(df)):v.to_csv(RESULT/f'fusion_{k}.csv',index=False)
if __name__=='__main__':main()
