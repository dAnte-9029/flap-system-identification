"""Linux-only read fence for the V6 historical projection. No source dataset samples."""
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
V6=HERE.parent/'periodic_architecture_v6'
V9=HERE.parent/'periodic_architecture_v9'
POP='historical_holdout'
CACHE=ROOT.parent/'periodic-dynamics-architecture-comparison-v6/experiments/periodic_architecture_v6/cache'/POP
ROSTER='968d8694fe118cbc60c8012027c863f93018ea75f4105be1b56d43ff001b68c5'


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def rules():
    roster=V6/'historical_roster.csv'
    assert hashlib.sha256(roster.read_bytes()).hexdigest()==ROSTER
    allowed={r['flight_id'] for r in rows(roster)}
    assert len(allowed)==28
    meta=CACHE/'source/flight_provenance.json'
    assert meta.resolve()==meta
    assert {r['flight_id'] for r in json.loads(meta.read_text())}==allowed
    assert (CACHE/'source').resolve()==CACHE/'source'
    projected=[r for r in rows(V9/'data_identity.csv') if r['population']==POP]
    assert len(projected)==9
    for r in projected:
        path=CACHE/'source'/r['source']
        assert path.resolve().parent==CACHE/'source' and not path.is_symlink()
        assert int(r['flights'])==28
        yield path
    yield meta
    native=CACHE/'native/test'
    assert native.resolve()==native
    for path in [native/name for name in ('windows.parquet','hRAW.npy','hAVG.npy','u.npy')]+list(native.glob('s[0-9]*.npz')):
        assert path.resolve().parent==native and not path.is_symlink()
        yield path
    for name in ['velocity_rate_multistep_v1/dataset_manifest.json','velocity_rate_multistep_v1/flight_provenance.json',
                 'canonical_v0.4_training_ready_split_measured_massprops_ratio8_phasefix_v3/dataset_manifest.json']:
        yield ROOT/'dataset'/name
    yield ROOT/'configs/data'
    yield ROOT/'experiments'
    for v,name in [(5,'frozen_models.csv'),(7,'supplemental_models.csv')]:
        yield ROOT.parent/f'periodic-dynamics-architecture-comparison-v{v}/experiments/periodic_architecture_v{v}/results'/name
    for r in rows(V9/'identity.csv'):
        if r['arm']=='C1' and r['train_steps']=='100':
            weight=Path(r['path'])
            assert weight.name=='best_through_144.pt' and weight.resolve()==weight
            yield weight
            base=CACHE.parents[1]/'results'/POP
            if r['extra']=='True':
                base=ROOT.parent/'periodic-dynamics-architecture-comparison-v7/experiments/periodic_architecture_v7/results'/POP/'supplement'
            yield base/'predictions'/(r['id']+'.npy')
    yield CACHE.parents[1]/'results'/POP/'windows.parquet'
    for system in ['/usr','/etc','/sys','/dev','/proc',sys.prefix,'/var/cache/fontconfig']:
        yield Path(system)


def restrict():
    # x86_64 Landlock ABI 1. Apply before exec, inherited by every library thread and worker.
    assert os.uname().machine=='x86_64' and __debug__
    libc=ctypes.CDLL(None,use_errno=True)
    def checked(n):
        if n<0:
            raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
        return n
    abi=checked(libc.syscall(444,0,0,1))
    read=ctypes.c_uint64(4)
    fd=checked(libc.syscall(444,ctypes.byref(read),8,0))
    paths=list(rules())
    for p in paths:
        parent=os.open(p,os.O_PATH|os.O_CLOEXEC)
        attr=(ctypes.c_uint64*2)(4,parent)
        checked(libc.syscall(445,fd,1,ctypes.byref(attr),0))
        os.close(parent)
    checked(libc.prctl(38,1,0,0,0))
    checked(libc.syscall(446,fd,0))
    os.close(fd)
    try:
        (ROOT/'AGENTS.md').read_bytes()
    except PermissionError:
        print('Landlock ABI',abi,'read fence active, negative control denied, 28 roster IDs,',
              '9 scoped projections only, dataset metadata only',flush=True)
    else:
        raise AssertionError('read fence failed')


if __name__=='__main__':
    restrict()
    os.environ['MPLCONFIGDIR']=str(HERE/'cache/mpl')
    if sys.argv[1:]==['--check']:
        os.execv(sys.executable,[sys.executable,'-B','-c',
            'from inputs import roster; print(len(roster("historical_holdout")[0]),"whitelisted")'])
    assert len(sys.argv)==1
    os.execv(sys.executable,[sys.executable,'-B',str(HERE/'run.py'),'--stage','full','--population',POP])
