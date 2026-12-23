import time
start=time.monotonic()
from science import *
import multiprocessing as mp
import psutil, threading, signal, traceback

def binding():
    ids=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(ids)==2 and len(set(ids))==2 and torch.cuda.device_count()==2
    for i,name in enumerate(ids):
        if name.isdigit():
            name=subprocess.check_output(['nvidia-smi','-i',name,'--query-gpu=uuid','--format=csv,noheader'],text=True,stderr=subprocess.DEVNULL).strip()
        norm=lambda z:str(z).lower().removeprefix('gpu-').replace('-','')
        assert norm(torch.cuda.get_device_properties(i).uuid)==norm(name)

def worker(card,queue,gate,epoch):
    now=lambda:time.monotonic()-epoch
    binding()
    torch.cuda.set_device(card)
    # Legacy tensor helper hardcodes device zero. Preserve as_tensor on current logical card.
    import scoring
    v.fit.tensor=scoring.tensor=lambda a:torch.as_tensor(a,device="cuda")
    assert v.fit.input_args.__globals__["tensor"] is v.fit.tensor
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    b,r=data()
    cache={}
    records=[]
    for f,s in jobs[card::2]:
        t0=now()
        ref,c=frozen(f,s)
        ix=np.flatnonzero(r.fold==f)
        rows=r[r.fold!=f].reset_index(drop=True)
        plans,_=v.fit.sampling_plan(rows,s,8000,False)
        digest=hashlib.sha256(np.concatenate([p[2].ravel() for p in plans.values()]).astype('<i8').tobytes()).hexdigest()
        assert digest==c['sample_sha']
        del plans
        ref.net=fit_final.build_arm('wide',s).cuda().eval()
        ref.net.load_state_dict(c['network'])
        db=tr.take(b,ix)
        prefix(ref,db)
        replay=tr.predict(ref,db)
        saved=prediction('wide',f,s,ix)
        np.testing.assert_allclose(replay,saved,atol=5e-5,rtol=1e-5)
        records.append(dict(card=card,fold=f,seed=s,start=t0,end=now(),max_abs=float(abs(replay-saved).max()),binding=True))
    pd.DataFrame(records).to_csv(LOCAL/f'replay{card}.csv',index=False)
    gate.wait()
    while True:
        item=queue.get()
        if item is None:break
        f,s=item
        tag=f'{s}_{f}'
        t0=now()
        torch.cuda.reset_peak_memory_stats()
        ref,c=frozen(f,s)
        net=fit_final.build_arm('wide',s).cuda()
        if f not in cache:
            learn=np.flatnonzero(r.fold!=f)
            batch=tr.take(b,learn)
            h,t=tr.encoded(ref,batch)
            y=(v.fit.tensor(batch['y'][:,26:])-ref.ym)/ref.ys
            w=v.fit.tensor(np.asarray(c['stats']['weights'],dtype='f4'))
            assert w.shape==(8,) and all(torch.isfinite(x).all() for x in (h,t,y,w))
            cache[f]=h,t,y,w,r.iloc[learn].reset_index(drop=True),tr.take(b,np.flatnonzero(r.fold==f))
            del batch
        h,t,y,w,rows,db=cache[f]
        def objective(ix):
            l=loss(net(h[ix],t[ix])-y[ix],w)
            return l,l.new_zeros(())
        torch.cuda.synchronize()
        begin=now()
        # Keep the exact final Adam state in the local archive.
        import inspect
        src=inspect.getsource(tr.optimize)
        assert src.count("return digest")==1
        scope=vars(tr).copy()
        exec(src.replace("return digest","return digest,opt"),scope)
        digest,opt=scope["optimize"](net,rows,s,objective,tag)
        torch.cuda.synchronize()
        end=now()
        assert digest==c['sample_sha']
        ref.net=net.eval()
        pred=tr.predict(ref,db)
        done=now()
        torch.save(opt.state_dict(),LOCAL/(tag+'.adam'))
        del opt
        torch.save(dict(c,arm='W_far',network=net.state_dict(),sample_sha=digest),LOCAL/(tag+'.pt'))
        np.save(LOCAL/(tag+'.npy'),pred)
        row=dict(card=card,fold=f,seed=s,start=t0,train_start=begin,train_end=end,end=now(),
            steps=8000,seconds=end-begin,steps_s=8000/(end-begin),prediction_s=done-end,
            peak_MiB=torch.cuda.max_memory_allocated()/2**20,sample_match=True)
        (LOCAL/(tag+'.json')).write_text(json.dumps(row))
        print('completed',f,s,round(end-begin,2),flush=True)

def monitor(stop):
    root=psutil.Process()
    ids=os.environ['CUDA_VISIBLE_DEVICES']
    with (LOCAL/'samples.csv').open('x') as fp:
        print('time,card,util,MiB,W,cpu,rss_GiB',file=fp)
        last={}
        while not stop.is_set():
            tick=time.monotonic()
            rss=cpu=0
            for p in [root,*root.children(recursive=True)]:
                try:
                    p=last.setdefault(p.pid,p)
                    cpu+=p.cpu_percent()
                    rss+=p.memory_info().rss/2**30
                except psutil.NoSuchProcess:pass
            if rss>46 or cpu>1200:os.kill(os.getpid(),signal.SIGTERM)
            for i,name in enumerate(ids.split(',')):
                vals=[]
                try:
                    output=subprocess.check_output(['nvidia-smi','-i',name,'--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],stderr=subprocess.DEVNULL,text=True,timeout=1)
                    for x in output.strip().split(','):
                        try:vals.append(float(x))
                        except ValueError:vals.append(np.nan)
                except (OSError,subprocess.SubprocessError):pass
                print(tick-start,i,*(vals+[np.nan]*3)[:3],cpu,rss,sep=',',file=fp,flush=True)
            stop.wait(max(.1,3-time.monotonic()+tick))

def main():
    LOCAL.mkdir()
    (LOCAL/'logs').mkdir()
    now=lambda:time.monotonic()-start
    def abort(*args):raise RuntimeError('time, resource or termination guard')
    signal.signal(signal.SIGTERM,abort)
    signal.signal(signal.SIGALRM,abort)
    signal.alarm(int(14280-now()))
    ctx=mp.get_context('spawn')
    gate=ctx.Event()
    q=ctx.Queue()
    workers=[]
    stop=threading.Event()
    watcher=threading.Thread(target=monitor,args=(stop,))
    watcher.start()
    try:
        verify()
        synthetic()
        b,r=data()
        r.groupby(['fold','date']).agg(windows=('idx','size'),flights=('flight','nunique')).to_csv(HERE/'coverage.csv')
        ready=now()
        for card in range(2):
            p=ctx.Process(target=worker,args=(card,q,gate,start))
            p.start()
            workers.append(p)
        reduce(b,r,True)
        scored=now()
        while not all((LOCAL/f'replay{i}.csv').exists() for i in range(2)):
            assert all(p.is_alive() for p in workers)
            time.sleep(.25)
        print('preflight passed',flush=True)
        for job in jobs+[None,None]:q.put(job)
        release=now()
        gate.set()
        while any(p.is_alive() for p in workers):
            for p in workers:
                p.join(.5)
                assert p.exitcode in (None,0)
        assert all(p.exitcode==0 for p in workers)
        reduced=now()
        reduce(b,r,False)
        (LOCAL/'times.json').write_text(json.dumps(dict(ready=ready,scored=scored,release=release,reduction_start=reduced,total=now())))
    finally:
        for p in workers:
            if p.is_alive():p.terminate()
            p.join(5)
            if p.is_alive():p.kill();p.join()
        stop.set()
        watcher.join()
        signal.alarm(0)

if __name__=='__main__':
    main()
