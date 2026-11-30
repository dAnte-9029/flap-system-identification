"""Reconstruct causal additional observations only on frozen train/dev rows."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from pyulog import ULog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'mission_output'))
from metrics import roster
RAW = Path('/home/zn/QgcLogs')
GRID = Path('/home/zn/flap-system-identification/.worktrees/mission-cross-date-v9/experiments/mission_cross_date/.cache')
FIELDS = {
    'actuator_servos': ['control[0]', 'control[1]', 'control[2]'],
    'actuator_motors': ['control[0]'],
    'vehicle_rates_setpoint': ['roll','pitch','yaw'],
    'vehicle_torque_setpoint': [f'xyz[{i}]' for i in range(3)],
    'rate_ctrl_status': ['rollspeed_integ','pitchspeed_integ','yawspeed_integ'],
    'airspeed_validated': ['indicated_airspeed_m_s'],
    'airspeed': ['indicated_airspeed_m_s'],
    'differential_pressure': ['differential_pressure_pa'],
    'wind': ['windspeed_north','windspeed_east'],
    'rate_ctrl_terms': ['output[0]','output[1]','output[2]'],
    'actuator_outputs': ['output[0]','output[1]'],
    'vehicle_rate_ctrl_status': ['rollspeed_integ'],
}
EXEC = list(FIELDS)[:5]
AERO = ['airspeed_validated']

def reconstruct():
    (HERE/"cache").mkdir(exist_ok=True)
    audits, configs = [], []
    for split in ('train','dev'):
        r = roster(split)
        blocks = {k:np.full((len(r),26,len(FIELDS[k])+1),np.nan,'f4') for k in EXEC+AERO}
        for log, g in r.groupby('log'):
            with np.load(GRID/(g.key.iloc[0]+'.npz')) as grid:
                time = grid['time'][g.idx.to_numpy()[:,None]+np.arange(-25,1)]
            np.testing.assert_array_equal(time[:,-1],g.t_us)
            u = ULog(str(RAW/log), message_name_filter_list=list(FIELDS))
            ds = {s.name:s.data for s in u.data_list if s.multi_id==0}
            cfg = {k:v for k,v in u.initial_parameters.items() if k.startswith(('PWM_MAIN_FUNC','PWM_MAIN_REV','CA_SV_CS'))}
            configs.append(dict(log=log,firmware=u.msg_info_dict.get('ver_sw'),config=g.config.iloc[0],params=json.dumps(cfg,sort_keys=True),
                                changes=json.dumps([list(p) for p in u.changed_parameters if p[1] in cfg])))
            for topic,fields in FIELDS.items():
                row=dict(split=split,date=g.date.iloc[0],log=log,topic=topic,present=topic in ds)
                audits.append(row)
                if topic not in ds: continue
                d=ds[topic]
                t=d['timestamp'].astype('i8')
                sample=d.get('timestamp_sample',t).astype('i8')
                avail=np.maximum(t,sample)
                order=np.argsort(avail,kind='stable')
                jj=np.searchsorted(avail[order],time,'right')-1
                j=order[jj.clip(0)]
                age=(time-t[j])/1e6
                elapsed=np.diff(np.unique(t))
                source=d.get('airspeed_source',d.get('selected_airspeed_index'))
                valid=(jj>=0)&(age>=0)&(age<=.25)
                if topic=='airspeed_validated':
                    valid &= np.isin(source[j],[1,2,3]) if source is not None else False
                    if 'airspeed_sensor_measurement_valid' in d: valid &= d['airspeed_sensor_measurement_valid'][j].astype(bool)
                    row['sources']=str(np.unique(source[j]).tolist()) if source is not None else 'unknown'
                vals=np.stack([d.get(k,np.full(len(t),np.nan))[j] for k in fields],-1)
                ok=valid[...,None]&np.isfinite(vals)
                row.update(hz=1e6/np.median(elapsed) if len(elapsed) else np.nan,age_p50_ms=np.median(age)*1000,
                           age_p95_ms=np.quantile(age,.95)*1000,sample_age_p95_ms=np.quantile((time-sample[j])/1000,.95),
                           timestamp_sample='timestamp_sample' in d,finite_fresh=ok.mean(),per_field=json.dumps(ok.mean((0,1)).tolist()))
                if topic in blocks:
                    blocks[topic][g.index]=np.concatenate([np.where(ok,vals,np.nan),np.where(ok.any(-1),age,np.nan)[...,None]],-1)
        np.savez_compressed(HERE/'cache'/f'{split}.npz',**blocks)
    pd.DataFrame(audits).to_csv(HERE/'results/signals.csv.gz',index=False)
    pd.DataFrame(configs).to_csv(HERE/'results/configs.csv.gz',index=False)
if __name__=='__main__': reconstruct()
