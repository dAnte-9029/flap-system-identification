from v16 import *
import matplotlib.pyplot as plt
def main():
    d=pd.read_parquet(OUT/'neighbors.parquet')
    by=['fold','date','control','k','rep','threshold','first','last','axis']
    for col in ('knn_mse','v2_mse','dispersion','v2_mean_mse','radius'):
        d[col]*=d.n
    g=d.groupby(by)[['n','knn_mse','v2_mse','dispersion','v2_mean_mse','radius']].sum().reset_index()
    entire=g.query("threshold=='all'").drop(columns=['threshold']).rename(columns={'n':'eligible'})
    join=[c for c in by if c!='threshold']
    g=g.merge(entire[join+['eligible']],on=join)
    g['coverage']=g.n/g.eligible;g['skill']=1-g.knn_mse/g.v2_mse
    for col in ('knn_mse','v2_mse','dispersion','v2_mean_mse','radius'):g[col]/=g.n
    g.to_parquet(OUT/'neighbor_dates.parquet',index=False)
    w=pd.read_parquet(OUT/'neighbor_waves.parquet')
    corr=[]
    for keys,v in w.groupby(['date','control','first','rep','axis']):
        corr.append((*keys,len(v),v.v2_mse.corr(v.dispersion)))
    pd.DataFrame(corr,columns='date control first rep axis n corr'.split()).to_csv(OUT/'dispersion_error.csv',index=False)
    rows=[]
    for step in (4800,5600,6400,7200,8000):
        for seed in SEEDS:
            f=pd.read_csv(V15/'training_eval'/f'{AB_PHASE}_{seed}_{step}_metrics.csv.gz').query("scope=='new_mission' and horizon=='wave'")
            g=f.groupby('date')[['v_vec','w_vec','p','position_vec']].mean().mean()
            rows.append(dict(seed=seed,step=step,**g.to_dict()))
    pd.DataFrame(rows).to_csv(OUT/'v2_curve.csv',index=False)
    d=pd.read_parquet(OUT/'lead.parquet')
    st=ck(AB_PHASE,17)['stats']
    w=dict(zip(AXES,st['weights']/np.square(st['ys'])))
    d['sse']=d.mse*d.n
    d['scaled_sse']=d.sse*d.axis.map(w)
    e=d.groupby(['model','axis'])[['sse','scaled_sse']].sum().reset_index()
    e['weighted_share']=e.scaled_sse/e.groupby('model').scaled_sse.transform('sum')
    e.to_csv(OUT/'energy.csv',index=False)
    d=pd.read_csv(OUT/'hold_transfer.csv.gz')
    means=d.groupby(['model','date','seed','first','last']).p.mean().reset_index()
    means.to_csv(OUT/'hold_dates.csv',index=False)
    a=means.groupby(['model','first','last']).p.mean().unstack('model')
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    a.loc[[(11,25),(26,50),(50,50)],['V2','global','motion','local','shuffled']].set_axis(['220–500','520–1000','1000']).plot.bar(ax=ax,rot=0)
    ax.set(xlabel='Lead (ms), held command',ylabel='p RMSE (rad/s)',ylim=(.36,.52));fig.savefig(HERE/'figures/held_p.png',dpi=150)
if __name__=='__main__':main()
