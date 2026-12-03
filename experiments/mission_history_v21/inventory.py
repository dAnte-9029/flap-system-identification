from pathlib import Path
import csv
OUT=Path(__file__).resolve().parent
ENC=('GRU','TCN','MLP')
CELLS=('C','AC','BC','ABC')
DEV=[f'{e}-{m}' for e in ENC for m in CELLS]
DEV += ['GRU-ABC-'+v for v in ('origin','velocity','acontext','nodense','ctxinit','ctxonly','cap','a100','a300','b100','b200')]
OOF=[f'{e}-{m}' for e in ENC for m in ('ABC','BC')]+['GRU-ABC-nodense','GRU-ABC-cap','GRU-AB']
def jobs():
    for fold in (None,0,1,2):
        for arm in DEV+['GRU-AB'] if fold is None else OOF:
            for seed in (17,23,42):
                reused=arm=='GRU-ABC' or (fold is None and arm in ('GRU-C','GRU-AC','GRU-BC','GRU-AB'))
                phase=2 if arm.split('-')[-1] in ('nodense','ctxinit','ctxonly','cap') else 1
                if fold is not None or arm=='GRU-AB' or arm.endswith(('100','200','300')): phase=3
                yield arm,seed,fold,phase,'reuse_scores_and_verify' if reused else 'train'
if __name__=='__main__':
    with (OUT/'experiment_manifest.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n'); w.writerow(['arm','seed','held_fold','phase','action']);w.writerows(jobs())
