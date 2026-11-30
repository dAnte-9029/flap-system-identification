"""Native gyro cadence and signal energy strictly inside registered support."""
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import welch
from pyulog import ULog
from catalog import RAW,RESULT
from support import *


def measure(item):
    log,rows=item
    angular=ULog(str(RAW/log),message_name_filter_list=['vehicle_angular_velocity']).get_dataset('vehicle_angular_velocity').data
    pub=angular['timestamp'].astype('i8')
    ts=angular.get('timestamp_sample',pub).astype('i8')
    p=angular['xyz[0]']
    out=[]
    for ident,g in rows.groupby(['domain','date','flight']):
        # Merge overlapping forecast windows so physical time is counted only once per flight/cohort.
        origins=np.sort(g.t_us.unique())
        blocks=np.split(origins,np.flatnonzero(np.diff(origins)>1000000)+1)
        energy=np.zeros(3)
        duration=np.zeros(3)
        diffs=[];seconds=0;short=0
        for b in blocks:
            loc=np.flatnonzero((ts>=b[0]+20000)&(ts<=b[-1]+1000000)&np.isfinite(p))
            if len(loc)<2:continue
            delta=np.diff(ts[loc]);cuts=np.flatnonzero((delta<=0)|(delta>60000))+1
            for ix in np.split(loc,cuts):
                if len(ix)<2:continue
                dt=np.diff(ts[ix]);diffs.extend(dt)
                span=(ts[ix[-1]]-ts[ix[0]])/1e6
                if span<1:short+=1;continue
                fs=1e6/np.median(dt)
                # Keep each native segment on its own median cadence; no spectrum crosses gaps.
                t=np.arange(ts[ix[0]],ts[ix[-1]],1e6/fs)
                freq,power=welch(np.interp(t,ts[ix],p[ix]),fs=fs,nperseg=min(len(t),round(fs)),detrend='constant')
                step=freq[1]-freq[0]
                for i,(lo,hi) in enumerate([(0,11),(11,25),(25,np.inf)]):
                    if freq[-1]<=lo or (np.isfinite(hi) and fs/2+1<hi):continue
                    mask=(freq>=lo)&(freq<hi)
                    energy[i]+=span*power[mask].sum()*step
                    duration[i]+=span
                seconds+=span
        e=np.divide(energy,duration,out=np.full(3,np.nan),where=duration>0)
        q=np.quantile(diffs,[.05,.5,.95])/1000 if diffs else np.full(3,np.nan)
        out.append(dict(zip(['domain','date','flight'],ident),source_clock='timestamp_sample' if 'timestamp_sample' in angular else 'timestamp',
            seconds=seconds,short_runs=short,dt_p05_ms=q[0],dt_median_ms=q[1],dt_p95_ms=q[2],
            median_hz=1000/q[1],p_lt11=e[0],p_11to25=e[1],p_ge25=e[2],seconds_above25_observable=duration[2]))
    return out


if __name__=='__main__':
    ro=roster()
    inv=pd.read_csv(RESULT/'inventory.csv').set_index('log')
    assert (inv.loc[ro.log.unique(),'status']=='admitted').all()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[rec for batch in pool.map(measure,ro.groupby('log')) for rec in batch]
    pd.DataFrame(rows).to_csv(RESULT/'native_gyro_flight.csv',index=False)
