"""Independent diagnostics of the raw pitot and EKF wind reliability fields."""
from signals import HERE, RAW, ULog, roster, np, pd

def main():
    rows=[]
    for split in ('train','dev'):
        for log,g in roster(split).groupby('log'):
            u=ULog(str(RAW/log),message_name_filter_list=['airspeed','airspeed_quality_input','wind','differential_pressure','airspeed_validated'])
            ds={s.name:s.data for s in u.data_list if s.multi_id==0}
            time=g.t_us.to_numpy()
            for topic,keys in {
                'airspeed':['confidence','device_id','indicated_airspeed_m_s'],
                'airspeed_quality_input':['device_id','valid','rate_valid','input_source'],
                'wind':['variance_north','variance_east','tas_innov','tas_innov_var','beta_innov','beta_innov_var'],
                'differential_pressure':['device_id','error_count','differential_pressure_pa'],
                'airspeed_validated':['airspeed_source','indicated_airspeed_m_s']}.items():
                if topic not in ds:continue
                d=ds[topic]
                t=np.maximum(d['timestamp'],d.get('timestamp_sample',d['timestamp'])).astype('i8')
                j=np.searchsorted(t,time,'right')-1
                assert np.all(np.diff(t)>=0)
                good=(j>=0)&(time-t[j.clip(0)]<=250000)
                for k in keys:
                    if k not in d:continue
                    vals=d[k][j[good]]
                    vals=vals[np.isfinite(vals)]
                    q=np.quantile(vals,[0,.5,.95,1]) if len(vals) else [np.nan]*4
                    rows.append(dict(split=split,log=log,topic=topic,field=k,finite_fresh=len(vals)/len(g),
                                     minimum=q[0],median=q[1],p95=q[2],maximum=q[3]))
    pd.DataFrame(rows).to_csv(HERE/'results/air_quality.csv.gz',index=False)
if __name__=='__main__':main()
