from paper import *
from evaluation import V19,v16
def main():
    idx=int(pd.read_csv(OUT/'wave_origins.csv').query("condition=='ordinary'").row.iloc[0])
    with np.load(OUT/'corrections/joint_direct_17.npz') as z:
        j=np.flatnonzero(z['rows']==idx).item()
        c=z['correction'][j]
    old=np.load(V19/'predictions/joint_direct_17.npy',mmap_mode='r')[j]
    y=v16.array('dev_y')[idx,26:]
    corrected=np.load(OUT/'predictions/Full_17.npy',mmap_mode='r')[j]
    base=old.copy()
    base[:10]-=c
    ms=np.arange(1,51)*20
    rows=[]
    fig,pan=plt.subplots(2,4,figsize=(12,5))
    for a,ax in enumerate(pan.flat):
        for name,v in [('measured',y),('base path',base),('hard exit',old),('smooth exit',corrected)]:
            ax.plot(ms[:17],v[:17,a],label=name,lw=1.25)
            rows.extend((name,int(t),axes[a],val) for t,val in zip(ms[:17],v[:17,a]))
        ax.axvspan(200,300,color='gray',alpha=.09)
        ax.set(xlabel='Lead (ms)',ylabel=labels[a])
    pan[0,-1].legend(fontsize=7)
    save(fig,'local_base_and_exit')
    pd.DataFrame(rows,columns=['model','ms','axis','value']).to_csv(DEST/'local_base_and_exit.csv',index=False)
    d=pd.read_parquet(OUT/'date_scores.parquet').reset_index()
    z=d.query("split=='train' and band=='20-100'").set_index(['arm','seed','date'])
    diff=z.loc['wide'][['speed','rate']]-z.loc['Full'][['speed','rate']]
    fig,pan=plt.subplots(1,2,figsize=(10,3.2))
    for ax,m in zip(pan,['speed','rate']):
        diff[m].unstack('seed').plot.bar(ax=ax,legend=m=='rate')
        ax.set(xlabel='Held flight date',ylabel='Paired '+m+' RMSE reduction')
        ax.tick_params(axis='x',rotation=55)
    save(fig,'held_dates')
    diff.to_csv(DEST/'held_dates.csv')
if __name__=='__main__':main()
