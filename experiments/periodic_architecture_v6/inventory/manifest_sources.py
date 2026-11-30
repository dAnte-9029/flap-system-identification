"""Inventory raw flight recordings using metadata. No candidate model receives a sample."""
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import zipfile

import pandas as pd
import yaml

from ulog_metadata import structure

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MAIN = Path('/home/zn/flap-system-identification')
HOME = MAIN.parent
QGC = HOME/'QgcLogs'
DS = MAIN/'dataset'
NATIVE = DS/'velocity_rate_multistep_v1'
PX4 = HOME/'PX4-Autopilot'
MIRROR = HOME/'数据'
NATIVE_CONFIG = yaml.safe_load((REPO/'configs/data/velocity_rate_multistep_v1.yaml').read_text())
sys.path.insert(0,str(REPO/'src'))
from system_identification.data.velocity_rate_dataset import FIELDS
M9 = '14f0f5a53668e615d83b27e4a256f19ca3e828dd'


def read_json(path):
    return json.loads(path.read_text())


def sha_file(stream):
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def git_data(path, ref, file):
    return subprocess.check_output(['git', '-C', str(path), 'show', ref + ':' + file])


def date_of(name):
    result = re.search(r'(20\d\d)[.-](\d\d?)[.-](\d\d?)(?!\d)',Path(name).name)
    if not result:
        result = re.search(r'(20\d\d)[.-](\d\d?)[.-](\d\d?)', str(name))
    if result:
        return f'{result[1]}-{int(result[2]):02d}-{int(result[3]):02d}'
    return ''


def discover():
    # Include hidden files (e.g. AppleDouble) and ignored datasets, skip Git object storage.
    args = ['rg','--files','--hidden','--no-ignore','-0','-g','!**/.git/**',
            '-g','*.[uU][lL][gG]',str(HOME),'/data/zn']
    proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.stderr:
        (HERE/'walk_limitations.txt').write_text(proc.stderr.decode())
    if proc.returncode not in (0,1) and 'Permission denied' not in proc.stderr.decode():
        raise RuntimeError(proc.stderr.decode())
    files = sorted(Path(p.decode()) for p in proc.stdout.split(b'\0') if p)
    root_counts = Counter(p.relative_to(HOME).parts[0] if p.is_relative_to(HOME) else '/data/zn' for p in files)
    locations = [*sorted(str(p) for p in HOME.iterdir() if p.is_dir()),'/data/zn']
    pd.DataFrame([dict(root=p,loose_ulg_paths=root_counts.get(Path(p).name if p!='/data/zn' else p,0))
                  for p in locations]).to_csv(HERE/'roots.csv',index=False)
    return files


def firmware_check(ids):
    registered = {r['commit']:{} for r in read_json(NATIVE/'firmware_sources/source_manifest.json')}
    checks = []
    statuses = {}
    for rev in sorted(set(ids)-{''}):
        outcomes = []
        for file,expected in NATIVE_CONFIG['verified_firmware_source_sha256'].items():
            frozen = NATIVE/'firmware_sources'/rev/file
            if rev in registered and frozen.is_file():
                actual = hashlib.sha256(frozen.read_bytes()).hexdigest()
                source = 'frozen firmware archive'
            else:
                p = subprocess.run(['git','-C',str(PX4),'show',rev+':'+file],capture_output=True)
                actual = hashlib.sha256(p.stdout).hexdigest() if not p.returncode else ''
                source = 'local PX4 git'
            result = 'match' if actual==expected else ('different' if actual else 'unavailable')
            outcomes.append((file,result))
            checks.append(dict(firmware=rev,file=file,source=source,expected=expected,actual=actual,status=result))
        if all(r=='match' for _,r in outcomes):
            status='matches_all_seven'
        elif all(r=='match' for f,r in outcomes if not f.endswith('WingPhase.cpp')) and outcomes[0][1]=='different':
            status='wingphase_implementation_differs'
        elif any(r=='different' for _,r in outcomes):
            status='other_source_differences'
        else:
            status='not_resolved'
        statuses[rev]=status
    pd.DataFrame(checks).to_csv(HERE/'firmware.csv',index=False)
    return statuses


def main():
    files=discover()
    qmeta=read_json(QGC/'analysis_out/flight_segments_20260906_20261013_inventory.json')
    qindex={x['log_path']:x for x in qmeta['inventory']}
    registered=defaultdict(list)
    for row in read_json(NATIVE/'flight_provenance.json'):
        registered[row['sha256']].append(row)
    historical_sha={name:r['sha256'] for name,r in qindex.items()}
    m9=pd.read_csv(io.BytesIO(git_data(REPO,M9,'experiments/mission_cross_date/results/identity.csv'))).fillna('')
    protected=set(m9.loc[m9.protected,'log'])
    for row in m9.itertuples():
        if row.identity:
            assert historical_sha.setdefault(row.log,row.identity)==row.identity
    canon_reg=yaml.safe_load((REPO/'configs/data/canonical_dataset_registry.yaml').read_text())
    canon=DS/canon_reg['default_dataset_id']
    canonical={}
    canon_observations={}
    for row in pd.read_csv(canon/'all_logs.csv').itertuples():
        source=read_json(Path(row.source_samples_path).parent/'source_manifest.json')
        rel=str(Path(source['source_log_path']).relative_to(QGC))
        assert historical_sha.setdefault(rel,source['source_log_sha256'])==source['source_log_sha256']
        canonical[rel]=row.split
        prep=read_json(Path(row.source_samples_path).parent/'preprocessing_report.json')
        canon_observations[rel]='|'.join(sorted(set(prep['topics_present'])&set(FIELDS)))
    aug_path=MAIN/'docs/audits/results/2026-09-02_august_ulg_audit_summary.json'
    august={r['relative_path']:r for r in read_json(aug_path)['logs']}
    history_segments=pd.read_csv(QGC/'analysis_out/flight_segments_20260906_20261013_reviewed.csv')
    reviewed=defaultdict(dict)
    for r in history_segments.itertuples():
        reviewed[r.sha256][r.flight_index]=r
    april={}
    for f in DS.glob('scan_2026_4*.csv'):
        a=pd.read_csv(f)
        if 'log_path' in a and 'ver_sw' in a:
            april.update({str(Path(r.log_path).relative_to(QGC)):r for r in a.itertuples() if Path(r.log_path).is_relative_to(QGC)})
    blobs={}
    raw=subprocess.check_output(['git','-C',str(QGC),'ls-files','--stage','-z','--','*.ulg'])
    for line in raw.split(b'\0'):
        if line:
            v,path=line.split(b'\t',1)
            blobs[path.decode()]=v.split()[1].decode()
    for rel in protected:
        if rel not in historical_sha and rel in blobs:
            size = int(subprocess.check_output(['git','-C',str(QGC),'cat-file','-s',blobs[rel]]))
            if size < 200:
                pointer = subprocess.check_output(['git','-C',str(QGC),'cat-file','blob',blobs[rel]])
                oid = re.search(rb'^oid sha256:([a-f0-9]{64})$',pointer,re.M)
                if oid:
                    historical_sha[rel]=oid[1].decode()
    rows=[]
    logs={}
    pathkey={}
    for path in sorted(files, key=lambda p:(not p.is_relative_to(QGC),str(p))):
        rel=str(path.relative_to(QGC)) if path.is_relative_to(QGC) else ''
        mirror=str(path.relative_to(MIRROR)) if path.is_relative_to(MIRROR) else ''
        row=dict(path=str(path),qgc_relative=rel,bytes=path.stat().st_size,sha256='',linked_qgc_path='',
                 identity_basis='',file_type='ulog',git_blob=blobs.get(rel,''),log_key='',protected=False)
        rows.append(row)
        if path.name.startswith('._'):
            row.update(file_type='AppleDouble',identity_basis='sidecar_name')
            continue
        if not (rel or mirror) and path.is_relative_to(PX4/'docs/assets/flight_log_analysis'):
            row.update(file_type='upstream_boat_sample',identity_basis='PX4 docs path')
            continue
        expected=historical_sha.get(rel,'')
        if rel in protected:
            row['protected']=True
        elif mirror in protected or (not rel and any(path.name==Path(k).name for k in protected)):
            row['protected']=True
            if mirror in pathkey and (QGC/mirror).stat().st_size==row['bytes']:
                # Guard against reintroducing sealed copies. The mirror's content was not checked.
                row.update(linked_qgc_path=mirror,log_key=pathkey[mirror],identity_basis='suspected_copy_name_and_size')
            else:
                row.update(log_key='unresolved:'+str(path),identity_basis='protected_unknown_identity')
            continue
        if expected:
            row.update(sha256=expected,identity_basis='archived_sha256')
            if rel in qindex:
                assert qindex[rel]['size_bytes']==row['bytes']
        elif row['protected']:
            row['identity_basis']='archived_git_blob_only'
        else:
            with path.open('rb') as stream:
                row.update(sha256=sha_file(stream),identity_basis='computed_sha256')
        key=row['sha256'] or ('git:'+row['git_blob'] if row['git_blob'] else 'unknown:'+str(path))
        row['log_key']=key
        if rel:
            pathkey[rel]=key
        if key not in logs:
            logs[key]=dict(path=path,rel=rel,protected=row['protected'],sha=row['sha256'],names=[])
        if rel:
            logs[key]['names'].append(rel)
        logs[key]['protected'] |= row['protected']
    archives=[]
    for root in (QGC,MIRROR):
        for path in sorted(root.rglob('*.zip')):
            if path.name.startswith('._'):
                continue
            with zipfile.ZipFile(path) as packed:
                members=[v for v in packed.infolist() if v.filename.lower().endswith('.ulg')]
                archives.append(dict(path=str(path),ulg_entries=len(members)))
                for item in members:
                    sub=Path(item.filename)
                    sidecar=sub.name.startswith('._')
                    if not sidecar and any(sub.name==Path(k).name for k in protected):
                        raise ValueError('protected archive member requires identity-only matching: '+str(sub))
                    digest=''
                    if not sidecar:
                        with packed.open(item) as stream:
                            digest=sha_file(stream)
                        if digest not in logs:
                            raise ValueError('additional archive-only recording: '+item.filename)
                    rows.append(dict(path=f'{path}!/{item.filename}',qgc_relative='',bytes=item.file_size,sha256=digest,
                                     linked_qgc_path='',identity_basis='archive_sha256' if digest else 'sidecar_name',
                                     file_type='archive_ulog' if digest else 'archive_AppleDouble',log_key=digest,protected=False))
    pd.DataFrame(archives).to_csv(HERE/'zip_inventory.csv',index=False)
    records=[]
    for key,entry in logs.items():
        rels=entry['names']
        prior=registered.get(key,[])
        original=prior[0]['log_path'] if prior else (entry['rel'] or str(entry['path']))
        day=qindex.get(original,{}).get('date') or date_of(original)
        canonical_roles=sorted({canonical[k] for k in rels if k in canonical})
        dur_source=''; status=''; observation={}
        aug=next((august[n] for n in rels if n in august),{})
        if prior:
            r=prior[0]
            observation=dict(firmware=r['firmware'] or '',transmission_ratio=r['transmission_ratio'],airframe=r['parameters'].get('CA_AIRFRAME'),
                autostart=r['parameters'].get('SYS_AUTOSTART'),mapping_ok=all(r['parameters'].get(k)==v for k,v in NATIVE_CONFIG['required_mapping_parameters'].items()),
                sys_uuid=r['sys_uuid'] or '',boot_time_utc_us=r['boot_time_utc_us'] or '',
                observed_topics='|'.join(k for k,v in r['topic_support'].items() if v['rows']),native_rate_hz=r['native_rate_hz'],
                timing_source='registered reviewed segment',structural_status='frozen native provenance')
        elif not entry['protected']:
            try:
                observation=structure(entry['path'],NATIVE_CONFIG['required_mapping_parameters'],FIELDS)
            except (ValueError,IndexError,UnicodeDecodeError,KeyError,TypeError,OverflowError,FileNotFoundError,struct.error) as ex:
                observation=dict(structural_status='unreadable_or_unknown:'+str(ex)[:160])
        if aug and aug.get('firmware'):
            observation.setdefault('firmware',aug['firmware'].get('ver_sw',''))
            observation.setdefault('sys_uuid',aug['firmware'].get('sys_uuid',''))
            params=aug.get('selected_parameters',{})
            for fld,name in [('transmission_ratio','FLAP_RATIO'),('autostart','SYS_AUTOSTART'),('airframe','CA_AIRFRAME')]:
                if params.get(name) is not None: observation.setdefault(fld,params[name])
            obs=aug['topic_statistics']
            observation.setdefault('recorded_duration_s',aug.get('recorded_duration_s'))
            observation.setdefault('native_rate_hz',obs.get('vehicle_local_position',{}).get('median_rate_hz'))
            observation.setdefault('timing_source','August archived clock summary')
            observation.setdefault('observed_topics','|'.join(sorted(set(aug['key_topics_present'])&set(FIELDS))))
            observation.setdefault('structural_status','August archived audit')
        if not observation.get('firmware') and original in april:
            r=april[original]
            observation.update(firmware=str(r.ver_sw),transmission_ratio=getattr(r,'FLAP_RATIO',''),
               observed_topics='|'.join(k for k in FIELDS if getattr(r,k+'_present',False)),
               structural_status='April archived structural scan',duration_source='unavailable')
        if key in qmeta['audits']:
            m=qmeta['audits'][key]['meta']
            if m.get('end_us') and m.get('start_us'):
                observation['recorded_duration_s']=(m['end_us']-m['start_us'])*1e-6
        if not observation.get('observed_topics') and original in canon_observations:
            observation['observed_topics']=canon_observations[original]
        if not observation.get('structural_status'):
            observation['structural_status']='protected metadata only'
        boot=observation.get('boot_time_utc_us'); uid=observation.get('sys_uuid')
        physical=f'boot:{uid}:{boot}' if uid and boot else key
        recovered=any(any(s in n.lower() for s in ['_reconstructed','offset_1907800','offset_176e1000']) for n in rels)
        segments=[]
        if prior:
            for r in prior:
                segments.append(dict(flight_index=r['flight_index'],flight_id=r['flight_id'],start_us=r['start_us'],end_us=r['end_us'],
                    flight_duration_s=r['reviewed_duration_s'],duration_source='registered reviewed interval',segment_status='confirmed',
                    native_split=r['split'],sampling_group=r['sampling_group'],native_rate_hz=r['native_rate_hz']))
        elif key in reviewed:
            for idx,r in sorted(reviewed[key].items()):
                segments.append(dict(flight_index=idx,flight_id=f'{key}:{idx}',start_us=r.start_us,end_us=r.end_us,
                    flight_duration_s=r.duration_s,duration_source='reviewed interval' if r.status=='CONFIRMED' else 'excluded interval',
                    segment_status=r.status,review_reason=r.reason))
        elif aug.get('flight_analysis'):
            segments.append(dict(flight_duration_s=aug['flight_analysis']['airborne_duration_s'],duration_source='August airborne total, interval boundaries unknown',
                segment_status='archived_airborne_total'))
        else:
            segments.append(dict(duration_source='airborne interval unavailable',segment_status='unreviewed'))
        for seg in segments:
            rec=dict(sha256=entry['sha'],log_key=key,physical_log_id=physical,flight_id=key+':unsegmented',flight_index='',
                      qgc_relative=original,date=day,recovery_relation=('recovered; boot identified' if uid and boot else 'recovered; parent event unresolved') if recovered else '',
                      canonical_split='|'.join(canonical_roles),canonical_hardware_ratio=8.0 if canonical_roles else '',
                      native_split='',august_role=aug.get('recommended_split',''),august_config=aug.get('configuration_group',''),
                      protected_raw=entry['protected'])
            rec.update(observation)
            rec.update(seg)
            rec['physical_flight_id']=(f"{physical}:segment:{rec['start_us']}-{rec['end_us']}" if rec.get('start_us') and rec.get('end_us') else '')
            records.append(rec)
        for row in rows:
            if row['log_key']==key:row['physical_log_id']=physical
    fw=firmware_check([str(r.get('firmware') or '') for r in records])
    for r in records:
        r['firmware_contract']=fw.get(str(r.get('firmware','')),'not_resolved')
        hz=r.get('native_rate_hz') or None
        if not r.get('sampling_group'):
            r['sampling_group']='unknown' if hz is None else ('main_50hz' if hz>=30 else 'sparse_10hz' if hz>=5 else 'below_minimum')
        reasons=[]
        if r['sampling_group'] in ('sparse_10hz','below_minimum'): reasons.append('insufficient_native_state_rate')
        if r.get('missing_topics'): reasons.append('required_native_topic_absent')
        if r.get('mapping_ok') is False: reasons.append('control_mapping_mismatch')
        if r.get('changed_structural_parameters'): reasons.append('structural_parameter_change')
        if r.get('segment_status')=='EXCLUDED': reasons.append('flight_excluded_by_existing_review')
        if not r.get('transmission_ratio') and r.get('structural_status') in ('whole_file','incomplete_frame'): reasons.append('missing_logged_ratio')
        if not reasons:
            if r.get('recovery_relation','').endswith('unresolved'): reasons.append('unknown_recovery_parent')
            if r.get('firmware_contract')!='matches_all_seven': reasons.append('firmware_contract_unverified')
            if r.get('segment_status') not in ('confirmed','CONFIRMED'): reasons.append('reviewed_flight_interval_unconfirmed')
            if r.get('structural_status') not in ('whole_file','frozen native provenance'): reasons.append('incomplete_native_metadata')
            if r.get('mapping_ok') is not True: reasons.append('mapping_unverified')
            if not hz: reasons.append('native_rate_unknown')
            if r.get('missing_fields'): reasons.append('native_field_review_needed')
            r['compatibility']='uncertain' if reasons else 'basis_confirmed'
        else: r['compatibility']='incompatible'
        r['compatibility_reasons']='|'.join(reasons)
    f=pd.DataFrame(records).sort_values(['date','qgc_relative','flight_id'])
    assert f.flight_id.is_unique
    f.to_csv(HERE/'flights.csv',index=False)
    pd.DataFrame(rows).sort_values('path').to_csv(HERE/'log_paths.csv',index=False)
    print(f.groupby(['compatibility','native_split']).size().to_string())


if __name__=='__main__':
    main()
