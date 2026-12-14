"""Run from the V13 directory with the project interpreter."""
import os,sys,time,subprocess,fcntl
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode=True
from base13 import *
from audit13 import audit,check_data
from analysis13 import C,e15

def matrix():
    rows=[]
    for stage,models in [('E15',MODELS),('E16',LEAD),('E17',R)]:
        for seed,m in itertools.product(SEEDS,models):
            ref='RU' if m in R else 'MLP' if m=='mlp' else 'Full'
            for v in ([ref] if stage=='E15' else POOL if stage=='E16' else ADD):
                uid=f'{m}_{v}_{seed}'
                rows.append(dict(stage=stage,member=uid,gpu=study.physical_gpu(m,seed),depends='data' if stage=='E15' else f'{m}_{ref}_{seed}',
                                 path='results/e15.parquet' if stage=='E15' else f'cache/{uid}',restart='' if stage=='E15' else f'cache/{uid}/resume.pt'))
    return pd.DataFrame(rows)

def freeze(paths,name):
    obj={rel(p):digest(p) for p in paths}
    dest=RES/(name+'.json')
    if dest.exists():assert json.loads(dest.read_text())==obj
    else:dump(dest,obj)

def idle(g):
    while subprocess.check_output(['nvidia-smi','-i',str(g),'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
        print('waiting for free GPU',g,time.ctime(),flush=True)
        time.sleep(60)

if __name__=='__main__':
    task,*args=sys.argv[1:]
    start=time.monotonic()
    if task in ('remaining16','e16','resume'):
        from schedule16 import remaining
        remaining()
    elif task=='preflight':
        check_data()
        inputs.tapes(DEV,False)
        native()
    elif task=='e15':e15()
    elif task=='audit':audit(int(args[0]))
    elif task=='test':
        subprocess.run([sys.executable,'-m','pytest','-p','no:cacheprovider','-q','test_phase13.py'],check=True)
    elif task=='smoke':
        from smoke import smoke
        smoke()
    elif task=='fit':
        assert args[0].split("_")[1] in POOL, "E17 paused"
        from fit13 import fit
        fit(args[0])
    elif task=='status':
        print(pd.read_csv(RES/'jobs.csv').groupby(['stage','status']).size())
    elif task in ['queue','e17']:
        raise RuntimeError('E17 paused by request')
    else:
        import finish
        finish.run(task)
    print(task,'wall',time.monotonic()-start,'cpu',time.process_time())
