"""Causal Hall reconstruction on directly witnessed flights and coverage summaries."""
from pyulog import ULog
import pyarrow as pa
import pyarrow.parquet as pq
from data import *

def reconstruct():
    h=pd.read_csv(OUT/'phase_quality.csv')
    inventory=pd.read_csv(OUT/'identity.csv').set_index('log')
    w=pd.read_csv(V9_RESULTS/'windows.csv.gz')
    groups=dict(tuple(w.groupby('log')))
    archive=OUT/'hall_reconstruction.parquet';writer=None;summary=[]
    for row in h.itertuples():
        april=row.date.startswith('2026-04')
        ratio=8. if april else row.ratio
        if row.hall_pairs<5 or not (.94<row.hall_median_counts/(ratio*4096)<1.06) or row.hall_near_fraction<.8:continue
        assert not inventory.loc[row.log,'protected']
        u=ULog(str(RAW/row.log),message_name_filter_list=['hall_event','encoder_count'])
        ds={x.name:x.data for x in u.data_list if x.multi_id==0}
        enc=ds['encoder_count'];hall=ds['hall_event']
        et=enc['timestamp'].astype('i8');ct=enc['total_count'].astype('f8')
        ht=hall['timestamp'].astype('i8');pulse=hall['pulse_count'].astype('i8')
        changed=np.r_[True,np.diff(pulse)!=0];ht=ht[changed];pulse=pulse[changed]
        end=np.searchsorted(et,ht);valid=(end>0)&(end<len(et));end=end.clip(1,len(et)-1)
        valid&=(et[end]-et[end-1]<=40000)&(et[end]>et[end-1])
        anchors=np.interp(ht,et,ct)
        checked=np.r_[False,valid[:-1]&valid[1:]&(np.diff(pulse)==1)&(np.abs(np.diff(anchors)/(ratio*4096)-1)<.10)]
        if not checked.any():continue
        eligible_at=et[end].clip(min=ht)
        # Invalid subsequent edges invalidate the previous anchor too.
        g=groups[row.log];idx=np.unique(g.idx.to_numpy()[:,None]+np.arange(-25,51))
        with np.load(CACHE/(g.key.iloc[0]+'.npz')) as z:
            t=z['time'][idx];pf=z['phase'][idx]
        j=np.searchsorted(eligible_at,t,'right')-1;e=np.searchsorted(et,t,'right')-1
        good=(j>=0)&(e>=0);j=j.clip(0);e=e.clip(0)
        good&=checked[j]&(t-eligible_at[j]<600000)&(t-et[e]<=60000)
        j=j[good];e=e[good];tt=t[good];pf=pf[good]
        if len(j)==0:continue
        assert (et[end[j]]<=tt).all() and (ht[j]<=tt).all() and (et[e]<=tt).all()
        phase=np.remainder((ct[e]-anchors[j])*(2*np.pi/(ratio*4096)),2*np.pi)
        corrected=pf[:,1]*(row.ratio/ratio)
        df=pd.DataFrame(dict(log=row.log,grid_us=tt,raw_phase=pf[:,0],raw_hz=pf[:,1],reconstructed_phase=phase.astype('f4'),
                           ratio_corrected_hz=corrected.astype('f4'),anchor_event_us=ht[j],anchor_available_us=eligible_at[j]))
        tab=pa.Table.from_pandas(df,preserve_index=False)
        if writer is None:writer=pq.ParquetWriter(archive,tab.schema,compression='zstd')
        writer.write_table(tab)
        summary.append(dict(log=row.log,date=row.date,ratio=ratio,eligible_rows=len(tt),support_rows=len(t),
                    phase_change_deg=np.mean(np.abs(np.angle(np.exp(1j*(phase-pf[:,0])))))*180/np.pi,
                    mean_raw_hz=pf[:,1].mean(),mean_corrected_hz=corrected.mean()))
    if writer:writer.close()
    pd.DataFrame(summary).to_csv(OUT/'reconstruction_flights.csv',index=False)

def coverage():
    r=rows();records=[]
    for (k,m),g in r.groupby(['key','mode']):
        b,rr=load(g)
        vals=np.column_stack([b['y'][:,25],b['u'][:,26],b['phase'][:,25,1],b['extra'][:,26,0]])
        names=AXES+['roll_sp','pitch_sp','thrust','hz','pilot_extra_yaw_rad_s']
        for field,v in zip(names,vals.T):
            q=np.quantile(v,[0,.05,.5,.95,1])
            records.append(dict(log=g.log.iloc[0],date=g.date.iloc[0],split=g.split.iloc[0],mode=m,field=field,n=len(g),
                        mean=v.mean(),std=v.std(),minimum=q[0],p05=q[1],median=q[2],p95=q[3],maximum=q[4]))
    pd.DataFrame(records).to_csv(OUT/'input_distributions.csv.gz',index=False)
    inv=pd.read_csv(OUT/'identity.csv')
    fields=['date','log','status','firmware','config_group','vehicle_attitude_hz','vehicle_local_position_hz',
            'vehicle_angular_velocity_hz','wing_phase_hz','vehicle_attitude_setpoint_hz']
    inv[inv.date.str.startswith('2026-10')&~inv.protected][fields].to_csv(OUT/'october_metadata.csv',index=False)

if __name__=='__main__':reconstruct();coverage()
