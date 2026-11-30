"""Build a metadata-only protection/identity ledger before any telemetry is opened."""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
ROOT=Path('/home/zn/flap-system-identification')
RAW=Path('/home/zn/QgcLogs')
RESULT=HERE/'results'
CACHE=HERE/'.cache'
ARCH=ROOT/'docs/analysis/results/reference_dynamics_data_v1'
CONTRACT=ARCH/'training_contract'
BASE='acc876a57ea78548faf77ad7a74b1389412ea609'
TARGET=json.loads((CONTRACT/'manifest.json').read_text())['group']
SETTINGS={'Transformerphase':('L2','S0'),'Transformer':('L2','S0'),'AngTanh':('L2event','S2'),
          'M5':('L2','S2'),'M6':('L2','S2'),'GRU':('L2','S0'),'TCN':('L2','S2')}
SEEDS=(17,23,42)
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def date(path):
    x=re.search(r'(20\d{2})[-.](\d{1,2})[-.](\d{1,2})(?!\d)',Path(path).name)
    if not x: x=re.search(r'(20\d{2})[.-](\d{1,2})[.-](\d{1,2})',str(path))
    return '-'.join([x[1],x[2].zfill(2),x[3].zfill(2)]) if x else 'unknown'


def ledger():
    meta=RAW/'analysis_out/flight_segments_20260906_20261013_inventory.json'
    md={r['log_path']:r for r in json.loads(meta.read_text())['inventory']}
    sep=json.loads((ROOT/'dataset/trajectory_v3_september_expanded/manifest.json').read_text())
    roles=sep['split_contract']['assignments']
    aug=json.loads((ROOT/'dataset/trajectory_v1_august_f5_c4/manifest.json').read_text())['split_contract']['assignments']
    native=json.loads((ROOT/'dataset/velocity_rate_multistep_v1/split_manifest.json').read_text())
    protected_dates=set(native['dates']['test'])|{date(p) for p in aug['sealed_test']}
    blocked={Path(p).stem for k,v in {**{'aug_test':aug['sealed_test']},'sep_test':roles['sealed_test'],
                                       'reserved':roles['reserved_evaluation']}.items() for p in v}
    old_refs=set()
    for f in (ROOT/'dataset').glob('canonical*/all_logs.csv'):
        a=pd.read_csv(f,usecols=['log_id','split'])
        blocked.update(a.loc[a.split.str.lower().isin(['test','sealed_test','reserved']),'log_id'].astype(str).map(lambda x:Path(x).stem))
        old_refs.update(a.log_id.astype(str).map(lambda x:Path(x).stem))
    earlier=set()
    for f in (ROOT/'dataset').glob('canonical*/accepted_logs.csv'):
        earlier.update(pd.read_csv(f,usecols=['log_id']).log_id.astype(str))
    current={}
    for part in ('train','validation'):
        for p in pd.read_csv(CONTRACT/f'{part}_mode3.csv').log_id.unique():current[p]=part
    seen_traj={p:k for k in ('train','validation') for p in roles[k]}
    nsplit={r['sha256']:r['split'] for r in native['assignments']}
    exp=ROOT/'.worktrees/velocity-rate-dataset-v1/experiments/velocity_rate_gru64_round1'
    native_used={}
    for role in ('train','validation'):
        ids=pd.read_parquet(exp/f'{role}_windows.parquet',columns=['flight_id']).flight_id.unique()
        native_used.update({x.split(':')[0]:role for x in ids})
    # Archive and raw-log roots can use renamed files; use the existing identity inventory.
    historical_sha=sep['source']['ulog_sha256']
    names={historical_sha[p]:p for p in seen_traj}
    preferred={h:r['log_path'] for h,r in {x['sha256']:x for x in native['assignments']}.items()}
    preferred.update(names)
    protected_hash={r['sha256'] for r in md.values() if r['date'] in protected_dates or Path(r['log_path']).stem in blocked}
    out=[]
    for path in sorted(RAW.rglob('*.ulg')):
        p=path.relative_to(RAW).as_posix()
        rec=md.get(p,{})
        day=rec.get('date',date(p))
        hx=rec.get('sha256','')
        original=preferred.get(hx,rec.get('duplicate_of') or p)
        old=seen_traj.get(original,'')
        state='candidate'
        if path.name.startswith('._'):state='filesystem_metadata'
        elif day in protected_dates or path.stem in blocked or hx in protected_hash:state='protected'
        elif original!=p:state='alias'
        other=[]
        if old:other.append('trajectory_v3_'+old)
        if hx in nsplit:other.append('native_registry_'+nsplit[hx])
        if hx in native_used:other.append('native_GRU_windows_'+native_used[hx])
        if path.stem in old_refs:other.append('canonical_split')
        if path.stem in earlier:other.append('canonical_preprocessing')
        for role,ps in aug.items():
            if p in ps:other.append('august_trajectory_'+role)
        out.append(dict(log=p,date=day,identity=hx,canonical=original,status=state,
                        series_role=current.get(original,''),historical='|'.join(other) or 'no_matching_record',
                        protected=state=='protected',historical_trajectory=old))
    df=pd.DataFrame(out)
    # Older archives lack a hash ledger. Equal file size identifies candidates for an
    # exact-identity check; only unprotected candidate payloads can be hashed here.
    allowed=df.index[df.status=='candidate']
    sizes=pd.Series({i:(RAW/df.at[i,'log']).stat().st_size for i in allowed})
    for _,matches in sizes.groupby(sizes):
        if len(matches)<2:continue
        seen={}
        for i in matches.index:
            path=df.at[i,'log']
            hx=df.at[i,'identity'] or digest(RAW/path)
            df.at[i,'identity']=hx
            if hx in seen:
                df.loc[i,['status','canonical']]=['alias',seen[hx]]
            else:seen[hx]=path
    assert all(p in set(df.loc[df.status=='candidate','log']) for p in current)
    assert not df.query("status=='candidate'").date.isin(protected_dates).any()
    return df
