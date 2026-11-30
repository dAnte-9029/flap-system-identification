"""Audit only v9-admitted, nonprotected ULogs. All future-derived QC is label-side."""
from concurrent.futures import ProcessPoolExecutor
import subprocess
from pyulog import ULog
from paths import *

TOPICS=['wing_phase','encoder_count','hall_event','position_setpoint_triplet','vehicle_gps_position',
        'vehicle_control_mode','manual_control_setpoint','vehicle_status']
FILES={'phase':'src/modules/wing_phase/WingPhase.cpp','math':'src/modules/wing_phase/WingPhaseMath.cpp',
       'encoder':'src/drivers/encoder/as5600/AS5600.cpp','att':'src/modules/fw_att_control/FixedwingAttitudeControl.cpp',
       'rate':'src/modules/fw_rate_control/FixedwingRateControl.cpp'}
def blobs(sha):
    def git(*args):
        return subprocess.run(['git','-C',str(PX4),*args],capture_output=True,text=True)
    out={}
    for k,p in FILES.items():
        key=sha+':'+p
        r=git('rev-parse','--verify',key)
        out[k+'_blob']=r.stdout.strip() if r.returncode==0 else ''
    att=git('show',sha+':'+FILES['att']).stdout
    out['manual_rate_add']=('body_rates_setpoint(2) += math::constrain(_manual_control_setpoint.yaw' in att and
                            '_vcontrol_mode.flag_control_manual_enabled' in att)
    return out

def held(ds,grid,field,ttl):
    t=np.maximum(ds['timestamp'],ds.get('timestamp_sample',ds['timestamp'])).astype('i8')
    assert np.all(np.diff(t)>=0)
    j=np.searchsorted(t,grid,'right')-1
    age=grid-t[np.maximum(0,j)]
    return ds[field][j.clip(0)],(j>=0)&(age<=ttl)

def audit(args):
    record,g,fw=args
    log=record['log'];day=record['date']
    assert not record['protected'] and record['status']=='admitted' and day not in ('2026-09-08','2026-09-19')
    checksum=digest(RAW/log)
    old=record['identity']
    if pd.notna(old) and old!=checksum:raise ValueError('identity mismatch: '+log)
    u=ULog(str(RAW/log),message_name_filter_list=TOPICS)
    ds={d.name:d.data for d in u.data_list if d.multi_id==0}
    w=ds['wing_phase'];ts=w['timestamp'].astype('i8')
    count=w['total_count' if 'total_count' in w else 'encoder_total_count'].astype('f8')
    ratio=float(record['ratio']);nominal=4096*ratio
    base=count-w['phase_unwrapped_rad'].astype('f8')*nominal/(2*np.pi)
    with np.load(CACHE/(g.key.iloc[0]+'.npz')) as z:
        time=z['time']; pf=z['phase']
    origins=g.idx.to_numpy();ix=origins[:,None]+np.arange(-26,51)
    np.testing.assert_array_equal(time[origins],g.t_us)
    support=np.zeros(len(time),bool);support[ix]=True
    def inside(t):
        j=np.searchsorted(time,t,'right')-1
        return (j>=0)&(j<len(time))&support[j.clip(0,len(time)-1)]&(t<=time[-1]+20000)
    def cycle_stats(v,ideal):
        return (len(v),np.median(v) if len(v) else np.nan,np.mean((v>.8*ideal)&(v<1.2*ideal)) if len(v) else np.nan)
    delta=np.diff(base);j=np.flatnonzero((np.abs(delta)>1000)&inside(ts[1:])&inside(ts[:-1])&np.isfinite(delta))
    inferred=delta[j]
    ni,med,frac=cycle_stats(inferred,nominal)
    direct=np.array([])
    if 'hall_event' in ds and 'encoder_count' in ds:
        hall=ds['hall_event'];ht=hall['timestamp'].astype('i8');pulse=hall['pulse_count'].astype('i8')
        keep=np.r_[True,np.diff(pulse)!=0];ht=ht[keep];pulse=pulse[keep]
        en=ds['encoder_count'];et=en['timestamp'].astype('i8')
        e=np.searchsorted(et,ht)
        good=(e>0)&(e<len(et));e=e.clip(1,len(et)-1)
        good&=(et[e]-et[e-1]<40000)&inside(ht)
        cnt=np.interp(ht,et,en['total_count'].astype('f8'))
        direct=np.diff(cnt)[good[1:]&good[:-1]&(np.diff(pulse)==1)&(np.diff(ht)>30000)&(np.diff(ht)<800000)]
    nh,mh,fh=cycle_stats(direct,32768 if day.startswith('2026-04') else nominal)
    dcount=np.diff(count);insidep=inside(ts[1:])&inside(ts[:-1])
    meta=dict(log=log,date=day,sha256=checksum,firmware=record['firmware'],ratio=ratio,native_samples=int(insidep.sum()),
              count_reverse=float(np.mean(dcount[insidep]<0)) if insidep.any() else np.nan,
              hall_pairs=nh,hall_median_counts=mh,hall_near_fraction=fh,zero_changes=ni,
              zero_step_median_counts=med,zero_near_fraction=frac)
    ph=pf[ix,0].astype('f8');hz=pf[ix,1]
    arc=np.angle(np.exp(1j*np.diff(ph,axis=1)))
    rev=(arc<-.08).mean(1)
    span=np.abs(arc.sum(1)/(2*np.pi)-(.01*(hz[:,1:]+hz[:,:-1])).sum(1))/1.52
    cover=np.stack([((ph>=b*np.pi/4)&(ph<(b+1)*np.pi/4)).any(1) for b in range(8)],1).sum(1)
    err=np.abs(arc-.02*np.pi*(hz[:,1:]+hz[:,:-1]))
    meta.update(reverse_fraction=np.mean(arc<-.08),span_disagreement_hz=np.mean(span),octants=np.mean(cover),
                short_zero_fraction=np.mean(np.abs(inferred)<.8*nominal) if ni else np.nan)
    if day.startswith('2026-04'):return meta,None
    reason=np.full(len(g),'admitted',object)
    def reject(bad,why):reason[(reason=='admitted')&bad]=why
    reject(not all(fw[k+'_blob'] for k in FILES),'unverified_firmware')
    direct_good=nh>=5 and abs(mh/nominal-1)<=.06 and fh>=.8
    proxy_good=ni>=5 and abs(med/nominal-1)<=.06 and frac>=.8
    # When separate pulses are logged they must agree; otherwise use the onboard accepted zero-count changes.
    reject(not (proxy_good and (nh<5 or direct_good)),'hall_cycle_count_mismatch_or_missing')
    reject(cover<8,'incomplete_cycle_coverage')
    reject(rev>.04,'reverse_phase')
    reject(span>.18,'frequency_phase_disagreement')
    reject(np.max(err,axis=1)>1.30,'phase_jump')
    v=ds['vehicle_control_mode']
    manual,mvalid=held(v,time,'flag_control_manual_enabled',1200000)
    reject(~(mvalid[ix] & (manual[ix]==(g['mode'].to_numpy()[:,None]==15))).all(1),'control_mode_gate')
    tail,sv=held(ds['vehicle_status'],time,'is_vtol_tailsitter',1200000)
    reject(~(sv[ix]&(tail[ix]==0)).all(1),'unverified_fixed_wing_frame')
    mode=g['mode'].to_numpy()
    man,yrmax=u.initial_parameters.get('FW_MAN_YR_MAX'),u.initial_parameters.get('FW_Y_RMAX')
    yaw=np.full(len(time),np.nan)
    if 'manual_control_setpoint' in ds and man is not None and yrmax is not None and fw['manual_rate_add']:
        mc=ds['manual_control_setpoint'];stick,fresh=held(mc,time,'yaw',300000)
        valid,_=held(mc,time,'valid',300000)
        yaw=np.where(fresh&valid.astype(bool)&np.isfinite(stick),np.deg2rad(np.clip(stick*man,-yrmax,yrmax)),np.nan)
    reject((mode==15)&~np.isfinite(yaw[ix]).all(1),'pilot_yaw_unavailable')
    trip=ds.get('position_setpoint_triplet')
    task=np.full(len(g),'mission_target_unobserved',object)
    if trip is not None:
        typ,ok=held(trip,time,'current.type',1200000);vtrip,_=held(trip,time,'current.valid',1200000)
        good=(ok[ix]&vtrip[ix].astype(bool)).all(1)
        task[good]='mission_transition_or_other'
        for n,tag in [(2,'loiter'),(0,'position')]:task[good&(typ[ix]==n).all(1)]=tag
        fresh_origin=ok[origins]&vtrip[origins].astype(bool)
    else:fresh_origin=np.zeros(len(g),bool)
    task[mode==15]='stabilized'
    gps=ds.get('vehicle_gps_position',{})
    gt=gps.get('timestamp',np.array([])).astype('i8');utc=gps.get('time_utc_usec',np.array([])).astype('i8')
    valid_utc=utc>1500000000000000
    if valid_utc.any():
        offset=int(np.median((utc-gt)[valid_utc]))
        utc_origin=time[origins]+offset
        gps_day=pd.to_datetime(utc_origin,unit='us',utc=True).tz_convert('Asia/Shanghai').strftime('%Y-%m-%d')
        reject(gps_day!=day,'utc_date_mismatch')
    else:
        utc_origin=np.zeros(len(g),dtype='i8');reject(True,'no_physical_utc_identity')
    out=g.assign(sha256=checksum,task_v10=task,fresh_origin=fresh_origin,reason=reason,utc_us=utc_origin)
    np.save(DATA/(g.key.iloc[0]+'_yaw.npy'),yaw.astype('f4'))
    return meta,out

def main():
    OUT.mkdir(exist_ok=True);DATA.mkdir(exist_ok=True)
    inv=pd.read_csv(V9_RESULTS/'inventory.csv')
    w=pd.read_csv(V9_RESULTS/'windows.csv.gz')
    denied=set(inv.loc[inv.protected,'identity'].dropna())
    a=inv[inv.status.eq('admitted')&inv.date.str[:7].isin(['2026-04','2026-09'])].copy()
    assert not a.protected.any() and not set(a.identity.dropna())&denied
    firm={s:blobs(s) for s in a.firmware.unique()}
    pd.DataFrame([dict(firmware=s,**b) for s,b in firm.items()]).to_csv(OUT/'firmware.csv',index=False)
    groups=dict(tuple(w.groupby('log')))
    args=[(r,groups[r['log']],firm[r['firmware']]) for r in a.to_dict('records')]
    with ProcessPoolExecutor(4) as pool:results=list(pool.map(audit,args))
    h=pd.DataFrame([r[0] for r in results])
    assert h.sha256.is_unique and not set(h.sha256)&denied
    h.to_csv(OUT/'phase_quality.csv',index=False)
    windows=pd.concat([r[1] for r in results if r[1] is not None],ignore_index=True)
    # Different logs overlapping in absolute in-flight UTC are ambiguous identities.
    spans=windows.query("reason=='admitted'").groupby(['date','flight','log']).utc_us.agg(['min','max']).reset_index()
    for _,g in spans.groupby('date'):
        for a in g.itertuples():
            other=g[(g.log!=a.log)&(g['max']+1000000>=a.min-520000)&(g['min']-520000<=a.max+1000000)]
            if len(other):windows.loc[(windows.flight==a.flight)&(windows.reason=='admitted'),'reason']='ambiguous_physical_overlap'
    assert not windows.duplicated(['sha256','t_us']).any()
    usable=windows[windows.reason=='admitted'].copy()
    mission=usable[usable['mode']==3]
    counts=mission.groupby('date').size()
    additional=sorted(d for d in counts.index if d>'2026-09-07')
    # One median-sized Mission date per chronological block (ties break by date).
    dev=[sorted(block,key=lambda d:(abs(counts[d]-np.median(counts.loc[block])),d))[0]
         for block in np.array_split(additional,5)]
    dev=set(dev+['2026-09-07'])
    windows['split']=np.where(windows.date.isin(dev),'dev','train')
    windows.loc[windows.reason!='admitted','split']='excluded'
    windows.to_csv(OUT/'window_contract.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    kept=windows[windows.reason=='admitted']
    kept.groupby(['date','split','config','mode','task_v10']).agg(flights=('flight','nunique'),windows=('idx','size')).to_csv(OUT/'coverage.csv')
    windows.groupby(['log','date','reason']).size().rename('windows').to_csv(OUT/'rejections.csv')
    inv=inv.merge(h[['log','sha256']],on='log',how='left')
    inv['v10_windows']=inv.log.map(kept.groupby('log').size()).fillna(0).astype(int)
    inv.to_csv(OUT/'identity.csv',index=False)
    nb=len(kept.query("split=='train' and mode==3"))
    nm=len(kept.query("split=='train'"))
    budget=lambda n:3200+400*max(2,int(np.ceil((8*n-3200*32)/(128*400))))
    conf=dict(parent=BASE,dev_dates=sorted(dev),train_dates=sorted(set(kept.date)-dev),
              mission_training_windows=nb,mixed_training_windows=nm,mission_long_steps=budget(nb),
              mixed_long_steps=max(budget(nm),budget(nb)),primary_schedule='S0_then_constant_0.0001',seeds=list(SEEDS))
    (OUT/'split.json').write_text(json.dumps(conf,indent=2)+'\n')
    print(conf,flush=True);print(windows.reason.value_counts(),flush=True)
if __name__=='__main__':main()
