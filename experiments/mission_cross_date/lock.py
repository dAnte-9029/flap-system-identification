import json
from catalog import *

def main():
    windows=pd.read_csv(RESULT/'windows.csv.gz')
    cohorts=windows.groupby(['cohort','date','task']).agg(flights=('flight','nunique'),windows=('idx','size')).reset_index()
    cohorts.to_csv(RESULT/'coverage.csv',index=False)
    ck=[]
    for model,(loss,sched) in SETTINGS.items():
        for seed in SEEDS:
            p=HERE.parent/'mission_objective/weights'/f'{model}_{loss}_{sched}_{seed}_3200.pt'
            ck.append(dict(model=model,loss=loss,schedule=sched,seed=seed,step=3200,path=str(p.relative_to(REPO)),sha256=digest(p),source=BASE))
    pd.DataFrame(ck).to_csv(RESULT/'checkpoints.csv',index=False)
    paths=[HERE/'program.md',HERE/'research.yaml',HERE/'catalog.py',HERE/'screen.py',RESULT/'inventory.csv',RESULT/'identity.csv',RESULT/'windows.csv.gz',RESULT/'checkpoints.csv']
    clock=HERE.parent/'mission_phase_augmented'
    import yaml
    paths.extend([clock/'models.py', (clock/yaml.safe_load((clock/'research.yaml').read_text())['frequency']['profile']).resolve()])
    lock=dict(base=BASE,sha256={str(p.relative_to(REPO)):digest(p) for p in paths},windows=len(windows))
    (RESULT/'lock.json').write_text(json.dumps(lock,indent=2)+'\n')

if __name__=='__main__':main()
