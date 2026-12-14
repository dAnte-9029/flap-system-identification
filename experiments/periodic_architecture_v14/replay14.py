"""Causal prefix, offline state interventions and native sample scoring."""
from loss14 import *
from scipy.sparse import csr_matrix
import multiprocessing as mp
from types import SimpleNamespace
from functools import lru_cache
KS=[1,5,10,25,50,100]
ends=[10,25,50,100]

def tapes14(pop):
    native=archives.population(pop)[0]
    if pop==HIST:
        _,link,_,prov=checked(pop)
        link.to_parquet(O/'historical_holdout_windows.parquet')
        dump(O/'historical_holdout_sources.json',prov)
    else:link=pd.read_parquet(O/'development_windows.parquet')
    ids,raw,avg,u,fut,truth=diag.tapes(pop)
    pd.testing.assert_frame_equal(ids,link[ids.columns])
    src=native.parents[1]/'source'/('samples_'+native.name+'.parquet')
    samples=pd.read_parquet(src,columns=['flight_id','state_publication_us',*diag.ATT,*diag.CONTROLS]).groupby('flight_id')
    for trace,g in ids.groupby('trace'):
        times=g.decision_us.to_numpy()[:,None]*1e-6+np.arange(-20,1)*.02
        s=samples.get_group(g.flight.iloc[0]).sort_values('state_publication_us')
        ix=np.searchsorted(s.state_publication_us*1e-6,times+1e-12,'right')-1
        assert ix.min()>=0
        quat=s[diag.ATT].to_numpy()[ix][:,:,[1,2,3,0]].reshape(-1,4)
        rot=diag.Rotation.from_quat(quat).as_matrix()[:,:,[0,2]].reshape(len(g),21,6)
        with np.load(native/(trace+'.npz')) as z:
            for key,h in [('raw',raw),('avg',avg)]:
                motion=[z[key+ch][z['pub'+ch].searchsorted(times+1e-12,'right')-1] for ch in 'vw']
                rebuilt=np.concatenate([*motion,s[diag.CONTROLS].to_numpy()[ix],rot],axis=-1).astype('f')
                np.testing.assert_array_equal(rebuilt,h[g.index])
    return ids,{'raw':raw,'avg':avg},u,fut,truth

class Channel:
    def __init__(self,native,ids,ch):
        self.j='vw'.index(ch)
        self.flight=ids.flight
        records=[None]*len(ids)
        for trace,g in ids.groupby('trace'):
            with np.load(native/(trace+'.npz')) as z:d=dict(z)
            t,x,pub=[d[k+ch] for k in ['t','raw','pub']]
            for r in g.itertuples():
                dec=r.decision_us*1e-6
                lo,hi=t.searchsorted([dec,dec+2],'right')
                left=d['left'+ch][lo:hi]
                w,p=kernel(t,x,left,lo,hi,pub,dec)
                ii,jj=np.nonzero(w)
                records[r.Index]=(t[lo:hi]-dec,left-dec,x[lo:hi],d['avg'+ch][lo:hi],p,ii,jj,w[ii,jj])
        tau,left,self.raw,self.avg,self.prefix,i,j,v=map(np.concatenate,zip(*records))
        off=np.cumsum([0]+[len(r[0]) for r in records])
        self.row=np.repeat(np.arange(len(ids)),np.diff(off))
        self.off=off[:-1]
        base=np.repeat(self.off,[len(r[5]) for r in records])
        self.A=csr_matrix((v,(i+base,j+base)),shape=(len(tau),)*2)
        strict(self.A@self.raw+self.prefix,self.avg)
        pos=(tau*50).clip(0,100)
        self.ix=np.ceil(pos).astype(int).clip(1,100)-1
        self.alpha=(pos-self.ix)[:,None]
        self.masks={('full',0,k):tau<=k/50+1e-10 for k in ends}
        for l,k in zip([0]+ends,ends):self.masks['interval',l,k]=(tau>l/50)&(tau<=k/50+1e-10)
        self.cover=[]
        for k in KS:
            edge=(self.ix//k*k)/50
            crossing=(edge>0)&(left<edge)
            # Require both interpolation knots of the lower limit in the same segment.
            lower=self.A.indices[self.A.indptr[:-1]]
            ok=(left>=edge)&(tau[lower]>edge)
            self.masks['inside',k,100]=ok
            self.cover.append(dict(channel=ch,k=k,n=len(tau),cross=int(crossing.sum()),inside=int(ok.sum()),
                                   windows=int(np.count_nonzero(np.add.reduceat(ok,self.off)))))
    def score(self,path,truth,k,raw,kind):
        sl=slice(3*self.j,3*self.j+3)
        ix=self.ix
        a=path[self.row,ix,sl]
        if k<100:
            reset=(ix>0)&(ix%k==0)
            a[reset]=truth[self.row[reset],ix[reset],sl]
        pred=a+(path[self.row,ix+1,sl]-a)*self.alpha
        sq={'avg':(pred-self.avg)**2}
        if raw:
            sq={'avg':(self.A@pred+self.prefix-self.avg)**2,'raw':(pred-self.raw)**2}
        frames=[]
        for (scope,start,end),mask in self.masks.items():
            if scope=='inside' and (start!=k or kind!='reset'):continue
            if scope=='interval' and kind!='local':continue
            if kind=='new' and end!=100:continue
            count=np.add.reduceat(mask,self.off)
            if not count.any():continue
            for rd,e in sq.items():
                if rd=='raw' and kind!='new':continue
                mse=np.add.reduceat(e*mask[:,None],self.off,axis=0)/np.where(count>0,count,np.nan)[:,None]
                df=pd.DataFrame(mse,columns=AXES[sl]).groupby(self.flight).mean()
                frames.append(df.assign(scope=scope,start=0 if scope=='inside' else start,end=end,rd=rd).set_index(['scope','start','end','rd'],append=True))
        return pd.concat(frames)

def init(pop):
    global ids,h,u,fut,truth,channels,folder,res,POP
    POP=pop
    torch.set_num_threads(1)
    folder=C/pop;folder.mkdir(exist_ok=True)
    res=O/pop;res.mkdir(exist_ok=True)
    ids,h,u,fut,truth=tapes14(pop)
    channels=[Channel(archives.population(pop)[0],ids,ch) for ch in 'vw']
    pd.DataFrame(sum([x.cover for x in channels],[])).to_csv(res/'coverage.csv',index=False)
    print(pop,'origin histories, clocks, quadrature verified',flush=True)

def measure(pred,tk,k,kind):
    return pd.concat([ch.score(pred,truth[tk],k,tk=='raw',kind) for ch in channels],axis=1).reset_index()

@torch.inference_mode()
def one(ident):
    r=weights().loc[ident]
    m,arm,n=r.architecture,r.configuration,r.train_steps
    dest=folder/(ident+'.parquet')
    if dest.exists():return
    full=m in nets and n==100
    path=C/'frozen'/(ident+'.pt')
    assert digest(path)==r.weight_sha256
    net=diag.model_for(SimpleNamespace(model=m,path=path),'cpu')
    hk='avg' if arm=='C3' else 'raw'
    tk='raw' if arm=='C1' else 'avg'
    diagnostic=(old(9)/'e8' if n==50 else old(8))
    def archived(tag):
        p=diagnostic/tag/POP/(ident+'.parquet')
        return pd.read_parquet(p) if p.exists() else None
    node=archived('diagnostics');native=archived('native')
    ref=truth[tk]
    records=[]
    for k,mode in ([(1,'state')] if not full else [(k,mode) for k in KS for mode in (['state','history'] if k<100 else ['state'])]):
        name=f'{ident}_{mode}_{k}'
        pf=folder/(name+'.npy')
        if pf.exists():pred=np.load(pf)
        else:
            parts=[]
            for i in range(0,len(ids),512):
                def tensor(x):return torch.from_numpy(x[i:i+512])
                hist=(tensor(h[hk])-net.mean)/net.scale
                tape=torch.cat([hist,(tensor(fut[hk])-net.mean)/net.scale],1) if mode=='history' else None
                ctrl=(tensor(u)-net.mean[6:10])/net.scale[6:10]
                t=(tensor(ref)-net.mean[:6])/net.scale[:6]
                z=diag.rollout(net,hist,ctrl,t[:,0],t,k,tape)
                parts.append((z*net.scale[:6]+net.mean[:6]).numpy())
            pred=np.concatenate(parts)
            np.save(pf,pred)
        assert pred.shape==ref.shape and np.isfinite(pred).all()
        kind='local' if k==1 and mode=='state' else 'reset'
        tab=measure(pred,tk,k,kind)
        native_err=node_err=np.nan
        if node is not None and (k,mode)!=(1,'history'):
            key='autonomous' if k==100 else f'reset_{k}_{mode}'
            g=node[node['mode']==key].sort_values(['flight','step_end'])
            err=((pred[:,1:]-ref[:,1:])**2).reshape(len(ids),10,10,6).mean(2)
            test=pd.DataFrame(err.reshape(len(ids),60)).groupby(ids.flight).mean()
            assert g.flight.tolist()==np.repeat(test.index,10).tolist()
            obs=test.values.reshape(-1,6)
            np.testing.assert_allclose(obs,g[AXES],atol=2e-5,rtol=5e-4)
            node_err=abs(obs-g[AXES].values).max()
        if native is not None and mode=='state' and k in [1,100]:
            rd='moving' if tk=='raw' else 'native'
            key='local' if k==1 else 'autonomous'
            g=native.query('mode==@key and readout==@rd').set_index(['flight','end'])[AXES]
            a=tab.query('scope=="full"').set_index(['flight','end'])[AXES]
            assert a.index.is_unique and g.index.is_unique and len(a)==len(g)
            np.testing.assert_allclose(a,g.loc[a.index],atol=2e-5,rtol=5e-4)
            native_err=abs(a-g.loc[a.index]).values.max()
            tab.loc[tab.scope=='full',AXES]=g.loc[a.index].values
        records.append(tab.assign(model=m,path='C1_avg' if tk=='raw' else arm,steps=n,seed=r.seed,k=k,mode=mode,
                                  node_error=node_err,native_error=native_err,file=pf.name,sha256=digest(pf)))
    pd.concat(records).to_parquet(dest,index=False)
    print(ident,len(records),flush=True)

def replay(pop):
    matrix=weights()
    jobs=matrix[(matrix.configuration!='C1')|((matrix.train_steps==100)&matrix.architecture.isin(nets))].index.tolist()
    assert len(jobs)==96
    if pop==DEV:
        import shutil
        (C/'frozen').mkdir(exist_ok=True)
        for ident in jobs:shutil.copyfile(matrix.loc[ident,'path'],C/'frozen'/(ident+'.pt'))
    init(pop)
    with mp.get_context('fork').Pool(7) as pool:list(pool.imap_unordered(one,jobs))
    df=pd.concat([pd.read_parquet(folder/(j+'.parquet')) for j in jobs])
    df[['file','sha256','node_error','native_error']].drop_duplicates().to_csv(res/'replay.csv',index=False)
    df.drop(columns=['file','sha256','node_error','native_error']).to_parquet(res/'reset.parquet',index=False)
if __name__=='__main__':replay(sys.argv[1])
