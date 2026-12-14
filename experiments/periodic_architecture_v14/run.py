"""Phase XIV entry point. Large artifacts stay under cache/."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,os,subprocess,argparse,json
D=Path(__file__).resolve().parent
P='/home/zn/anaconda3/envs/flap-train-gpu/bin/python'
assert os.path.samefile(P,sys.executable) and __debug__
os.chdir(D)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR=str(D/'cache/mpl'))
for p in ['cache','results','paper']:Path(p).mkdir(exist_ok=True)

def call(program,*args,log=None):
    subprocess.run([P,'-Bu',program+'.py',*args],stdout=log,stderr=subprocess.STDOUT,check=True)
def device(g):
    with open(f'cache/train{g}.log','a') as log:call('fit14',str(g),log=log)
def complete():
    assert len(list(Path('results').glob('*/done.json')))==6
def scoped(prog):
    complete()
    assert Path('results/selection.csv').exists()
    call('scoped14',prog)
def run(stage):
    if stage=='preflight':call('base14')
    elif stage=='test':call('loss14')
    elif stage=='e18':call('base14')
    elif stage=='e19-e21':
        call('replay14','development')
        call('effects14','partial')
    elif stage in ['train','resume']:
        assert all(Path('results',k).exists() for k in ['data.json','members.csv','loss_test.json','development_table.csv'])
        with ThreadPoolExecutor(2) as pool:list(pool.map(device,[0,1]))
        complete()
    elif stage=='selection':
        complete()
        call('training_check')
        call('evaluate14','freeze')
    elif stage=='e20':
        complete()
        call('evaluate14','development')
    elif stage=='history':
        scoped('replay14')
        scoped('evaluate14')
    elif stage=='statistics':call('effects14')
    elif stage=='verify':
        call('verify14','development')
        scoped('verify14')
        call('verify14','stats')
    elif stage=='paper':
        call('sources14')
        call('paper/plot')
    elif stage=='release':call('release14')
    elif stage=='all':
        for st in ['preflight','test','train','e19-e21','selection','e20','history','statistics','verify','paper','release']:run(st)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['preflight','test','e18','train','resume','e19-e21','selection','e20','history','statistics','verify','paper','release','all'])
    run(p.parse_args().stage)
