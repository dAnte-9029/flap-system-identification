"""Screen all nonprotected unique messages with the Mission preparation contract."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from pyulog import ULog
from catalog import *
sys.path[:0]=[str(REPO/'scripts'),str(REPO/'src')]
import prepare_reference_dynamics_data as original

TOPICS=list(dict.fromkeys(original.TOPICS+['manual_control_setpoint']))
REFERENCE_FIRMWARE='c9af571575af33d5403fbb479256848797c801e2'
EXTRA=next(iter(json.loads((CONTRACT/'additional_control_parameters.json').read_text()).values()))
old=pd.read_csv(CONTRACT/'windows.csv')
main_ids={log:set(g.origin_timestamp_us) for log,g in old[old['mode']==3].groupby('log_id')}
review=pd.read_csv(RAW/'analysis_out/flight_segments_20260906_20261013_reviewed.csv')
excludes=pd.read_csv(RAW/'analysis_out/ekf_window_exclusions_20260906_20261013/excluded_intervals.csv')


def screen(row):
    if row['status']!='candidate':return row,[]
    log=row['log']; day=row['date']
    try:
        u=ULog(str(RAW/log),message_name_filter_list=TOPICS)
    except Exception as exc:
        return dict(row,status='unreadable',reason=str(exc)[:120]),[]
    ds={d.name:d.data for d in u.data_list if d.multi_id==0}
    firmware=str(u.msg_info_dict.get('ver_sw','unknown'))
    pars={k:float(v) for k,v in u.initial_parameters.items() if k.startswith(original.PREFIXES)}
    group=original.configuration_id(firmware,pars)
    param={k:float(v) for k,v in u.initial_parameters.items() if k.startswith('TRIM_') or k in ('MAN_YR_MAX','SYS_AUTOSTART')}
    same=group==TARGET and param==EXTRA
    row.update(firmware=firmware,config_group=group,matching_configuration=same,ratio=pars.get('FLAP_RATIO'),parameter_changes=len(u.changed_parameters))
    for name in TOPICS:
        ts=ds.get(name,{}).get('timestamp',[])
        if len(ts)>1:
            row[name+'_hz']=(len(ts)-1)*1e6/(max(1,int(ts[-1])-int(ts[0])))
    required={'wing_phase':['phase_rad','flap_frequency_hz','phase_valid'],'vehicle_status':['nav_state','failsafe'],
              'vehicle_local_position':['vx','vy','vz','x','y','z','v_xy_valid','v_z_valid','vxy_reset_counter','vz_reset_counter'],
              'vehicle_angular_velocity':[f'xyz[{j}]' for j in range(3)],'vehicle_attitude':[f'q[{j}]' for j in range(4)]+['quat_reset_counter'],
              'vehicle_attitude_setpoint':[f'q_d[{j}]' for j in range(4)]+['yaw_sp_move_rate','thrust_body[0]','thrust_body[1]','thrust_body[2]'],
              'vehicle_land_detected':['landed'],'vehicle_control_mode':['flag_armed','flag_control_manual_enabled','flag_control_auto_enabled','flag_control_attitude_enabled','flag_control_rates_enabled','flag_control_climb_rate_enabled'],
              'actuator_servos':[f'control[{j}]' for j in range(3)],'actuator_motors':['control[0]']}
    for name in ('wing_phase','vehicle_attitude_setpoint','vehicle_angular_velocity','vehicle_attitude','vehicle_local_position'):
        row[name+'_complete']=all(key in ds.get(name,{}) for key in required[name])
    missing=[k for k,v in required.items() if not all(key in ds.get(k,{}) for key in v)]
    if 'vehicle_status' in ds and 'nav_state' in ds['vehicle_status']:
        row['modes_logged']='|'.join(map(str,np.unique(ds['vehicle_status']['nav_state'])))
    if getattr(u,'file_corruption',False):return dict(row,status='reported_corruption'),[]
    if missing:return dict(row,status='missing_contract_fields',reason='|'.join(missing)),[]
    if u.changed_parameters:return dict(row,status='parameter_change'),[]
    if not np.any(ds['wing_phase']['phase_valid']):return dict(row,status='no_valid_logged_phase'),[]
    at=ds['vehicle_attitude_setpoint']['timestamp']
    grid=np.arange(int(at[0]),int(at[-1]),20000,dtype='int64')
    if len(grid)<126:return dict(row,status='too_short'),[]
    def get(name,fields,lim=.06):
        if not all(k in ds.get(name,{}) for k in fields):
            return np.full((len(grid),len(fields)),np.nan),np.zeros(len(grid),bool),np.full(len(grid),np.inf)
        v,a,b=original.past_values(ds[name],fields,grid);age=np.maximum(a,b)
        return v,np.isfinite(v).all(1)&(age<=lim),age
    try:
        att,qa,_=get('vehicle_attitude',required['vehicle_attitude'])
        v,qv,_=get('vehicle_local_position',required['vehicle_local_position'])
        rate,qr,age=get('vehicle_angular_velocity',required['vehicle_angular_velocity'])
        ref,qref,_=get('vehicle_attitude_setpoint',required['vehicle_attitude_setpoint'])
        state,qs,_=get('vehicle_status',required['vehicle_status'],1.2)
        mo,qm,_=get('vehicle_control_mode',required['vehicle_control_mode'],1.2)
        land,ql,_=get('vehicle_land_detected',['landed'],1.2)
        phase,qp,_=get('wing_phase',required['wing_phase'])
        _,qc,_=get('actuator_servos',required['actuator_servos'])
        _,qmotor,_=get('actuator_motors',['control[0]'])
        manual,qman,_=get('manual_control_setpoint',['yaw','valid'],.3)
        trip,_,_=get('position_setpoint_triplet',['current.type','current.valid'],np.inf)
    except ValueError as e:
        return dict(row,status='clock_incompatible',reason=str(e)),[]
    nav=state[:,0]
    norm=lambda x: (np.linalg.norm(x,axis=1)>.9)&(np.linalg.norm(x,axis=1)<1.1)
    flags=qs&qm&ql&(mo[:,0]==1)&(mo[:,3]==1)&(mo[:,4]==1)&(land[:,0]==0)&(state[:,1]==0)
    flags&=((nav==15)&(mo[:,1]==1)&(mo[:,5]==0))|((nav==3)&(mo[:,2]==1))
    valid=flags&qa&qr&qv&qref&norm(ref[:,:4])&norm(att[:,:4])&(v[:,6:8]==1).all(1)&(np.abs(ref[:,6:8])<1e-6).all(1)&qc&qmotor&qp&(phase[:,2]==1)&(phase[:,1]>0)
    reset=np.r_[False,(np.diff(att[:,4])!=0)|(np.diff(v[:,8])!=0)|(np.diff(v[:,9])!=0)]
    rr=np.column_stack((np.deg2rad(original.euler(ref[:,:4])),ref[:,5])).astype('float32')
    typ=np.where(trip[:,1]==1,trip[:,0],-1)
    if valid.any():
        for col,x in [('speed',np.linalg.norm(v[:,:3],axis=1)),('frequency',phase[:,1]),('roll_ref',rr[:,0]),('pitch_ref',rr[:,1]),('thrust',rr[:,2])]:
            row[col+'_min'],row[col+'_max']=np.nanmin(x[valid]),np.nanmax(x[valid])
    accepted=valid&((nav!=15)|(qman&(manual[:,1]==1)))
    legit=review[review.sha256==row['identity']]
    banned=excludes[excludes.sha256==row['identity']]
    arr=[]; key=hashlib.sha256(log.encode()).hexdigest()[:16]
    drop_review=drop_manual=drop_prior=0
    for n,(a,b) in enumerate(original.chunks(valid,nav,reset)):
        for i in original.window_origins(a,b):
            if not accepted[i-26:i+51].all():
                drop_manual+=1;continue
            mode=int(nav[i]);types=typ[i-26:i+51]
            task='stabilized' if mode==15 else 'loiter' if np.all(types==2) else 'position' if np.all(types==0) else 'transition_unknown'
            is_orig=grid[i] in main_ids.get(log,()) and mode==3
            current=row['series_role']
            if is_orig:cohort='G0' if current=='validation' else 'TRAIN'
            elif current:cohort='same_flight_transfer'
            elif same and mode==3 and task=='loiter':
                cohort='G1' if day not in ('2026-09-06','2026-09-07') else 'same_date_new_flight'
            elif same:cohort='G2'
            else:cohort='G3'
            lo,hi=grid[i-26],grid[i+50]
            dates_ok=legit[(legit.status=='CONFIRMED')&(legit.start_us<=lo)&(legit.end_us>=hi)] if len(legit) else legit
            if not is_orig and len(legit) and (dates_ok.empty or ((banned.start_us<=hi)&(banned.end_us>=lo)).any()):
                drop_review+=1;continue
            flight=log if len(legit.flight_index.unique())<2 or is_orig else f"{log}#{int(dates_ok.iloc[0].flight_index)}"
            arr.append(dict(log=log,flight=flight,date=day,config=group,cohort=cohort,mode=mode,task=task,
                segment=n,key=key,idx=i,t_us=grid[i],history=row['historical']))
    row.update(contract_windows=len(arr),review_rejections=drop_review,manual_rejections=drop_manual)
    if not arr:return dict(row,status='no_qualified_window'),[]
    np.savez_compressed(CACHE/(key+'.npz'),time=grid,q=att[:,:4].astype('float32'),vel=v[:,:3].astype('float32'),
             pos=v[:,3:6].astype('float32'),rates=rate.astype('float32'),ref=rr,phase=phase[:,:2].astype('float32'),age=age.astype('float32'),
             manual_yaw=manual[:,0].astype('float32'))
    return dict(row,status='admitted',tasks='|'.join(sorted({r['task'] for r in arr}))),arr


def main():
    CACHE.mkdir(exist_ok=True);RESULT.mkdir(exist_ok=True)
    files=ledger()
    files.to_csv(RESULT/'identity.csv',index=False)
    rows=[]; windows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rec,w in pool.map(screen,files.to_dict('records'),chunksize=1):
            rows.append(rec);windows.extend(w)
    inv=pd.DataFrame(rows);df=pd.DataFrame(windows)
    assert not df.duplicated(['log','t_us']).any()
    assert not set(df.log)&set(inv[inv.protected].log)
    for name,role in [('TRAIN','train'),('G0','validation')]:
        x=df[df.cohort==name]
        ref=pd.read_csv(CONTRACT/f'{role}_mode3.csv')
        assert set(zip(x.log,x.t_us))==set(zip(ref.log_id,ref.origin_timestamp_us))
    inv.to_csv(RESULT/'inventory.csv',index=False)
    df.to_csv(RESULT/'windows.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(df.groupby('cohort').agg(windows=('idx','size'),flights=('flight','nunique'),dates=('date','nunique')),flush=True)


if __name__=='__main__': main()
