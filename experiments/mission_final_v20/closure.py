"""Separate quadrature, publication-grid alignment, and native estimator closure."""
from pathlib import Path
import numpy as np
import pandas as pd
from pyulog import ULog
from scipy.integrate import cumulative_trapezoid
OUT=Path(__file__).resolve().parent
ARCH=OUT.parent/'mission_output/archive'
rows=pd.read_csv(ARCH/'dev.csv.gz').query("scope=='new_mission'")
def array(key):
    return np.load(ARCH/f'dev_{key}.npy',mmap_mode='r')
def metric(x):
    return np.sqrt((x*x).sum(-1).mean())
records=[]
for (date,flight),g in rows.groupby(['date','flight']):
    raw=ULog(str(Path('/home/zn/QgcLogs')/flight),message_name_filter_list=['vehicle_local_position']).get_dataset('vehicle_local_position').data
    pub=raw['timestamp'].astype('i8')
    sample=raw.get('timestamp_sample',pub).astype('i8')
    native_v=np.stack([raw[k] for k in ('vx','vy','vz')],-1)
    native_p=np.stack([raw[k] for k in ('x','y','z')],-1)
    grid=g.t_us.to_numpy()[:,None]+20000*np.arange(51)
    pos=array('pos')[g.index]
    v=array('y')[g.index,25:,2:5].astype(float)
    psi=array('psi')[g.index]
    x,y=v[:,:,0].copy(),v[:,:,1].copy()
    v[:,:,0]=x*np.cos(psi)-y*np.sin(psi)
    v[:,:,1]=x*np.sin(psi)+y*np.cos(psi)
    indices=np.searchsorted(np.maximum(pub,sample),grid,side="right")-1
    np.testing.assert_allclose(v,native_v[indices],atol=4e-6,rtol=2e-6)
    np.testing.assert_allclose(pos,native_p[indices[:,1:]]-native_p[indices[:,:1]],atol=2e-5)
    right=(.02*v[:,1:]).cumsum(1)
    trap=(.01*(v[:,1:]+v[:,:-1])).cumsum(1)
    variants={'grid_right':right-pos,'grid_trapezoid':trap-pos}
    for clock,t in [('sample',sample),('publish',pub)]:
        assert (np.diff(t)>0).all()
        integ=cumulative_trapezoid(native_v,t/1e6,axis=0,initial=0)
        residual=np.stack([np.interp(grid,t,integ[:,i]-native_p[:,i]) for i in range(3)],-1)
        variants['native_'+clock]=residual[:,1:]-residual[:,:1]
    for arm,e in variants.items():
        records.append((date,flight,len(g),arm,metric(e),metric(e[:,-1]),1e6/np.median(np.diff(pub)),np.median(pub-sample)/1000))
df=pd.DataFrame(records,columns=['date','flight','windows','method','full_m','endpoint_m','median_hz','median_lag_ms'])
df.to_csv(OUT/'closure_flights.csv',index=False)
print(df.groupby(['method','date']).mean(numeric_only=True).groupby('method').mean())
