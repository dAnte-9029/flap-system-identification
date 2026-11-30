"""Offline comparison on identical ULog intervals; filtered signals never enter a predictor."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from pyulog import ULog
from scipy import signal, fft
from engine import RESULTS,V7,v7

ROOT=v7.prior.ROOT
LEVELS=json.loads((V7/'results/p_thresholds.json').read_text())
CUT=LEVELS['abs_grid_delta_p_rad_s']


def last(time,t):
    return np.searchsorted(time,t,side='right')-1


def spectrum(values,fs):
    n=int(round(fs))
    freq,power=signal.welch(values,fs=fs,nperseg=n,noverlap=n//2,axis=0,detrend='constant')
    return freq,power


def diagnostics():
    taps=signal.firwin(151,22.5,window=('kaiser',6.5),fs=200)
    highpass=signal.firwin(151,27.5,window=('kaiser',6.5),fs=200,pass_zero=False)
    clocks=[]; spectra=[]; spikes=[]; distort=[]; band_windows=[]
    bundles,stats=v7.prior.load_split('cpu')
    import torch
    from eval_phase import run_windows
    with torch.inference_mode():
        frozen=[v7.load_predictor('M5',seed,3200)[0] for seed in (17,23,42)]
        val=bundles[1]
        residual=np.stack([val['y'][:,26:,5].numpy()-run_windows(net,val)[:,:,5].numpy() for net in frozen])
    for split,b in zip(('train','validation'),bundles):
        for cache,rows in b['rows'].groupby('cache',sort=False):
            flight=rows.log_id.iloc[0]
            log=ULog(str(Path('/home/zn/QgcLogs')/flight),message_name_filter_list=['vehicle_angular_velocity','sensor_selection'])
            rec=log.get_dataset('vehicle_angular_velocity').data
            select=next((d.data for d in log.data_list if d.name=='sensor_selection'),None)
            ts=rec['timestamp_sample'].astype('int64')
            pub=np.maximum(ts,rec['timestamp'].astype('int64'))
            assert np.all(np.diff(ts)>0) and np.all(np.diff(pub)>=0)
            xyz=np.stack([rec[f'xyz[{i}]'] for i in range(3)],axis=1).astype(float)
            with np.load(ROOT/cache) as c:
                grid=c['timestamp_us'].astype('int64')
                used=np.unique(rows.origin_index.to_numpy()[:,None]+np.arange(-25,51))
                j=last(pub,grid[used])
                np.testing.assert_array_equal(c['rates_b'][used],xyz[j])
            device=[]
            if select is not None:
                selected=last(select['timestamp'],pub[j])
                assert selected.min()>=0
                device=select['gyro_device_id'][selected]
            meta=dict(split=split,flight=flight)
            delta=[]; ages=[]; attr=[]; spec={}; segments=0
            offsets=np.full((len(grid),3),np.nan)
            for gr in np.split(used,np.where(np.diff(used)!=1)[0]+1):
                if len(gr)<51: continue
                nr=np.where((ts>=grid[gr[0]])&(ts<=grid[gr[-1]]))[0]
                for ix in np.split(nr,np.where(np.diff(ts[nr])>30000)[0]+1):
                    if len(ix)<5: continue
                    tt=ts[ix]
                    delta.extend(np.diff(tt))
                    # A two-sided, centered FIR is strictly an offline label diagnostic.
                    regular=np.arange(tt[0],tt[-1]+1,5000)
                    if len(regular)<360: continue
                    native=np.stack([np.interp(regular,tt,xyz[ix,i]) for i in range(3)],1)
                    smooth=np.stack([signal.fftconvolve(native[:,i],taps,'same') for i in range(3)],1)
                    hf=np.stack([signal.fftconvolve(native[:,i],highpass,'same') for i in range(3)],1)
                    keep=gr[(grid[gr]>=regular[76])&(grid[gr]<=regular[-77])]
                    if len(keep)<51: continue
                    t=grid[keep]; j=last(pub,t)
                    aligned=np.stack([np.interp(t,regular,native[:,i]) for i in range(3)],1)
                    lp=np.stack([np.interp(t,regular,smooth[:,i]) for i in range(3)],1)
                    folded=np.stack([np.interp(t,regular,hf[:,i]) for i in range(3)],1)
                    held=xyz[j]
                    offsets[keep]=np.stack((held[:,0]-aligned[:,0],aligned[:,0]-lp[:,0],folded[:,0]),1)
                    ages.extend((t-ts[j])/1000)
                    d=np.diff(held[:,0])
                    rd=np.diff(aligned[:,0])
                    for k in range(1,len(t)):
                        switched=np.nan
                        if select is not None:
                            sel=last(select['timestamp'],pub[j[k-1:k+1]])
                            switched=float(select['gyro_device_id'][sel[0]]!=select['gyro_device_id'][sel[1]])
                        observed=xyz[j[k-1]:j[k]+1,0]
                        now=(abs(d[k-1])>=CUT)
                        attr.append((now,abs(rd[k-1])>=CUT,(ts[j[k]]-ts[j[k-1]])/1000,
                                     (t[k]-ts[j[k]])/1000,np.ptp(observed),
                                     switched))
                    interior=(regular>=t[0])&(regular<=t[-1])
                    # Second native estimate keeps the original message values and assumes the mean interval.
                    interior_ix=ix[(tt>=t[0])&(tt<=t[-1])]
                    native_fs=(len(interior_ix)-1)*1e6/(ts[interior_ix[-1]]-ts[interior_ix[0]])
                    for label,values,fs in [('native_interp',native[interior],200),('hold',held,50),
                                ('aligned',aligned,50),('antialias',lp,50),('folded_gt30',folded,50),('native_index',xyz[interior_ix],native_fs)]:
                        f,p=spectrum(values,fs)
                        for hz in range(51 if label.startswith('native') else 26):
                            if hz>f[-1]+.01: continue
                            key=(label,hz)
                            energy=np.array([np.interp(hz,f,p[:,a]) for a in range(3)])
                            if key not in spec: spec[key]=[np.zeros(3),0]
                            spec[key][0]+=energy*len(keep); spec[key][1]+=len(keep)
                    for a,axis in enumerate('pqr'):
                        distort.append(dict(meta,segment=segments,n=len(t),axis=axis,
                            timing_mse=np.mean((held[:,a]-aligned[:,a])**2),
                            filter_mse=np.mean((aligned[:,a]-lp[:,a])**2),total_mse=np.mean((held[:,a]-lp[:,a])**2)))
                    segments+=1
            for (mode,hz),(power,n) in spec.items():
                spectra.append(dict(meta,method=mode,hz=hz,n=n,**dict(zip('pqr',power/n))))
            a=np.array(attr)
            for name,mask in [('spike',a[:,0]>0),('ordinary',a[:,0]==0)]:
                vals=a[mask]
                spikes.append(dict(meta,kind=name,n=len(vals),aligned_spike_rate=vals[:,1].mean(),
                                   effective_interval_ms=vals[:,2].mean(),age_ms=vals[:,3].mean(),
                                   mean_native_range=vals[:,4].mean(),switch_events=vals[:,5].sum()))
            # Count native intervals including long gaps on the entire contract support.
            native_dt=np.concatenate([np.diff(ts[(ts>=grid[g[0]])&(ts<=grid[g[-1]])]) for g in
                                      np.split(used,np.where(np.diff(used)!=1)[0]+1)])
            switches=0 if select is not None else np.nan
            for g in np.split(used,np.where(np.diff(used)!=1)[0]+1):
                if select is None: break
                selection=select['gyro_device_id'][(select['timestamp']>=grid[g[0]])&(select['timestamp']<=grid[g[-1]])]
                initial=select['gyro_device_id'][last(select['timestamp'],grid[g[0]])]
                switches+=np.count_nonzero(np.diff(np.r_[initial,selection]))
            clocks.append(dict(meta,used_grid=len(used),interior_grid=len(ages),segments=segments,
                native_intervals=len(native_dt),effective_hz=1e6/native_dt.mean(),dt50_ms=np.median(native_dt)/1000,
                dt05_ms=np.quantile(native_dt,.05)/1000,dt95_ms=np.quantile(native_dt,.95)/1000,
                max_dt_ms=native_dt.max()/1000,gaps_gt30ms=(native_dt>30000).sum(),
                age50_ms=np.median(ages),age95_ms=np.quantile(ages,.95),device_ids='|'.join(map(str,np.unique(device))),
                switches=switches,cutoff=log.initial_parameters['IMU_GYRO_CUTOFF']))
            if split=='validation':
                steps=rows.origin_index.to_numpy()[:,None]+np.arange(1,51)
                change=offsets[steps]
                usable=np.isfinite(change).all((1,2))
                for i,seed in enumerate((17,23,42)):
                    err=residual[i,rows.index[usable]]
                    high=lambda x: fft.dct(x,axis=1,norm='ortho')[:,22:].ravel()
                    e=high(err)
                    for name,x in [('timing',change[usable,:,0]),('filter',change[usable,:,1]),('combined',change[usable,:,:2].sum(2)),('folded_gt30',change[usable,:,2])]:
                        v=high(x)
                        band_windows.append(dict(meta,seed=seed,source=name,windows=int(usable.sum()),
                            corr=np.corrcoef(e,v)[0,1],distortion_to_error_energy=(v@v)/(e@e),
                            projection_on_error=(v@e)/(e@e)))
    for name,rows in [('native_clock',clocks),('spectrum',spectra),('native_spikes',spikes),
                      ('grid_distortion',distort),('high_band_association',band_windows)]:
        pd.DataFrame(rows).to_csv(RESULTS/(name+'.csv'),index=False)


if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    diagnostics()
