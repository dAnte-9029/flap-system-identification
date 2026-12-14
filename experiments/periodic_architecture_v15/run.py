from pathlib import Path
import os,sys,subprocess,argparse,hashlib,json
d=Path(__file__).resolve().parent
os.chdir(d)
P='/home/zn/anaconda3/envs/flap-train-gpu/bin/python'
assert os.path.samefile(P,sys.executable) and __debug__
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR=str(d/'cache/mpl'))
for name in ['results','cache','paper']:Path(name).mkdir(exist_ok=True)
def call(name,*args):
    subprocess.run([P,'-Bu',name+'.py',*args],check=True)
def freeze():
    paths=['research.yaml','PLAN.md','common15.py','geometry.py','dynamics.py','replay.py','measure.py','independent.py','paired15.py','audit_stats.py','scoped.py','run.py']
    data={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
    path=Path('results/frozen.json')
    if path.exists():assert data==json.loads(path.read_text())
    else:path.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
def stage(action):
    if action=='preflight':call('common15')
    if action=='test':call('replay','development','test')
    if action=='development':
        call('replay','development')
        call('measure','development')
        call('paired15','development')
    if action=='history':
        freeze()
        for name in ['replay','measure']:call('scoped',name)
    if action=='statistics':call('paired15')
    if action=='verify':
        freeze()
        call('independent','development')
        call('scoped','independent')
        call('audit_stats')
    if action=='paper':call('paper/plot')
    if action=='release':call('release')
actions=['preflight','test','development','history','statistics','verify','paper','release']
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=actions+['all','resume'])
    name=p.parse_args().stage
    for a in (actions if name in ('all','resume') else [name]):stage(a)
