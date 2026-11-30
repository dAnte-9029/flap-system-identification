"""Recording conditions on the exact 34-flight support, plus signed residual associations."""
from metrics import *
from scipy.stats import spearmanr

def main():
    frame=roster('dev').query("scope=='new_mission'")
    native=pd.read_csv(ROOT.parent/'mission_cross_date/results/native_gyro_flight.csv')
    by_flight=pd.read_csv(RESULT/'experts_flight.csv.gz').query("horizon=='wave' and model=='P0'").groupby(['date','flight'])[['v_vec','w_vec','p']].mean().reset_index()
    native=native[native.flight.isin(by_flight.flight)]
    rec=by_flight.merge(native,on=['date','flight'],validate='one_to_one')
    assert len(rec)==34
    rec.to_csv(RESULT/'recording_flight.csv',index=False)
    ix=frame.index.to_numpy();y=array('dev_y')[ix];u=array('dev_u')[ix]
    rows=[]
    for seed in SEEDS:
        p=array(f'dev_P0_{seed}')[ix]
        err=(y[:,26:]-p).mean(1)
        for j,a in enumerate(AXES):
            features=dict(origin=y[:,25,j],hist_range=np.ptp(y[:,:26,j],axis=1),
                          hist_delta=y[:,25,j]-y[:,0,j],predicted_mean=p[:,:,j].mean(1),
                          predicted_range=np.ptp(p[:,:,j],axis=1),predicted_change=p[:,-1,j]-y[:,25,j])
            for c,n in enumerate(['roll','pitch','thrust']):
                features['history_'+n]=u[:,:26,c].mean(1)
                features['planned_'+n]=np.ptp(u[:,26:,c],axis=1)
            for k,z in features.items():
                rows.append(dict(seed=seed,axis=a,feature=k,rho=spearmanr(err[:,j],z).statistic))
    pd.DataFrame(rows).to_csv(RESULT/'signed_residual.csv',index=False)
if __name__=='__main__':main()
