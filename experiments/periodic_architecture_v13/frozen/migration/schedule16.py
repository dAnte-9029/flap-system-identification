from base13 import *
import subprocess,fcntl,time
from audit13 import audit

def update():
    jobs=pd.read_csv(RES/'matrix.csv').rename(columns={'gpu':'original_gpu'})
    states=[]
    for row in jobs.itertuples():
        folder=LOCAL/row.member
        if row.stage=='E15':state='verified'
        elif (folder/'done.json').exists():state='done'
        elif row.stage=='E17':state='paused'
        else:state='started' if folder.exists() else 'pending'
        states.append(state)
    jobs['status']=states
    jobs['gpu']=np.where(jobs.status=='paused',np.nan,1)
    jobs.to_csv(RES/'jobs.csv',index=False)
    return jobs

def remaining():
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
        freeze([RES/'initial0.csv',RES/'baseline0.csv',D/'audit13.py',D/'fit13.py',D/'schedule16.py'],'paired0')
        jobs=update()
        assert len(jobs.query("status=='paused'"))==9
        selected=jobs.query("stage=='E16' and original_gpu==0")
        assert len(selected)==9 and set(selected.member)<=set(a.index)
        for row in selected.itertuples():
            if row.status=='done':continue
            uid=row.member
            idle(1)
            print('start',uid,time.ctime(),flush=True)
            (LOCAL/uid).mkdir(exist_ok=True)
            update()
            with (D/'logs'/(uid+'.log')).open('a') as out:
                subprocess.run([sys.executable,'-Bu','run.py','fit',uid],stdout=out,stderr=subprocess.STDOUT,check=True)
            print('finish',uid,time.ctime(),flush=True)
            update()
