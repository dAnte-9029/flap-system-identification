from base13 import *
import subprocess,fcntl,time
from audit13 import audit

def update(running):
    jobs=pd.read_csv(RES/'matrix.csv').rename(columns={'gpu':'original_gpu'})
    states=[]
    for row in jobs.itertuples():
        folder=LOCAL/row.member
        if row.stage=='E15':state='verified'
        elif (folder/'done.json').exists():state='done'
        else:state='started' if folder.exists() else 'pending'
        states.append(state)
    jobs['status']=states
    def device(row):
        if row.stage=='E15':return 1
        if row.status=='done':return json.loads((LOCAL/row.member/'done.json').read_text())['gpu']
        return running.get(row.member)
    jobs['gpu']=[device(row) for row in jobs.itertuples()]
    jobs.to_csv(RES/'jobs.csv',index=False)
    return jobs

def remaining(stage):
    assert stage in ("E16", "E17")
    from __main__ import freeze,idle
    with (LOCAL/'gpu1.lock').open('w') as lock,(LOCAL/'gpu0.lock').open('w') as old:
        for stream in [lock,old]:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (RES/'initial0.csv').exists():
            idle(1)
            subprocess.run([sys.executable,'-Bu','-c','from audit13 import audit; audit(0,1)'],check=True)
        a=pd.read_csv(RES/'initial0.csv').set_index('id')
        b=pd.read_csv(RES/'baseline0.csv')
        assert len(b)==8 and (b.source_gpu==0).all() and (b.gpu==1).all()
        orders=pd.read_csv(RES/'baseline1.csv').groupby('seed').batch_sha256.first()
        assert (b.batch_sha256==b.seed.map(orders)).all()
        for key in ('research.yaml','models13.py','results/matrix.csv','results/data.json'):
            assert digest(D/key)==json.loads((RES/'freeze.json').read_text())[rel(D/key)]
        if stage=='E17':
            for name,sha in json.loads((RES/'dynamic16.json').read_text()).items():
                if not name.endswith('schedule16.py'):assert digest(D/name)==sha
            arms=a[a.index.str.contains('Current|Mean|Separate')]
            assert len(arms)==9 and (arms.groupby('reference')[['initial','shared','order','epochs']].nunique()==1).all().all()
        freeze([RES/'initial0.csv',RES/'baseline0.csv',D/'audit13.py',D/'fit13.py',D/'schedule16.py',D/'run.py'],stage+'_dispatch')
        jobs=update({})
        if stage=='E17':
            assert (jobs.query("stage=='E16'").status=='done').all()
            assert (jobs.query("stage=='E17' and original_gpu==1").status=='done').all()
        selected=jobs.query("stage==@stage and original_gpu==0 and status!='done'")
        pending=selected.member.tolist()
        assert set(pending)<=set(a.index)
        active={}
        next_log=0
        while pending or active:
            for g,(proc,uid) in list(active.items()):
                if proc.poll() is None:continue
                del active[g]
                print('finish',uid,g,proc.returncode,time.ctime(),flush=True)
                if proc.returncode:
                    for child,_ in active.values():child.wait()
                    update({})
                    raise RuntimeError(uid)
            if pending:
                busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
                for g,uuid in [(1,b.uuid.iloc[0]),(0,b.source_uuid.iloc[0])]:
                    if not pending or g in active or uuid in busy:continue
                    uid=pending.pop(0)
                    assert not (LOCAL/uid/'done.json').exists()
                    print('start',uid,g,time.ctime(),flush=True)
                    (LOCAL/uid).mkdir(exist_ok=True)
                    with (D/'logs'/(uid+'.log')).open('a') as out:
                        proc=subprocess.Popen([sys.executable,'-Bu','run.py','fit',uid],
                            env=dict(os.environ,V13_DEVICE=str(g)),stdout=out,stderr=subprocess.STDOUT)
                    active[g]=(proc,uid)
                if not active and time.monotonic()>next_log:
                    print('both GPUs occupied',time.ctime(),flush=True)
                    next_log=time.monotonic()+60
            current={uid:g for g,(_,uid) in active.items()}
            if current!=locals().get('prior_active'):
                update(current)
                prior_active=current
            if pending or active:time.sleep(3)
        update({})
