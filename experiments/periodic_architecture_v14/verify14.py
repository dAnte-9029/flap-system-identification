"""Independent native sample checks and recomputation using indexed flight draws."""
from base14 import *
import native_scores
from functools import lru_cache

def verify_native(pop,partial=False):
    if pop==HIST:checked(pop)
    out=O/pop;folder=C/pop
    native=archives.population(pop)[0]
    ids,raw,avg,u,future,truth=diag.tapes(pop)
    # One complete flight, plus one window on every other flight for interpolation.
    chosen=ids.groupby('flight').size().sort_values().index[len(archive.roster(pop)[0])//2]
    selected=ids.index[ids.flight==chosen]
    ix=selected.union(ids.groupby('flight').head(1).index)
    scorer=native_scores.NativeScores(ids.loc[ix],native)
    df=pd.read_parquet(out/'reset.parquet')
    new=None if partial else pd.read_parquet(out/'new.parquet')
    auto=pd.read_parquet(out/'auto.parquet')
    maxerr=interpolation=0.
    total=0
    for m in nets:
        for arm in ['C1','C2','C3']:
            tk='raw' if arm=='C1' else 'avg'
            path='C1_avg' if arm=='C1' else arm
            s=17
            ident=f'{m}_{arm}_{s}_n100'
            for k,mode in [(1,'state'),(1,'history'),(5,'state'),(10,'history'),(25,'state'),(50,'history'),(100,'state')]+(
                [(100,'new')] if arm=='C1' and not partial else []):
                if mode=='new':
                    f=folder/f'{m}_{s}_raw.npy'
                    ref=new.query('model==@m and seed==@s and selection=="raw" and rd=="avg"')
                else:
                    f=folder/f'{ident}_{mode}_{k}.npy'
                    ref=df.query('model==@m and seed==@s and steps==100 and path==@path and mode==@mode and k==@k and scope=="full"')
                pred=np.load(f,mmap_mode='r')
                if mode=='state' and k==100 and (pop==DEV or arm=='C1'):
                    r=archives.members().set_index('id').loc[ident]
                    original=np.load(archives.predictions(pop,r.extra)/(ident+'.npy'))
                    np.testing.assert_allclose(pred,original,atol=2e-4,rtol=1e-4)
                    interpolation=max(interpolation,float(abs(pred-original).max()))
                scores=scorer.score(pred[ix],truth[tk][ix],k,arm,ix,True)
                x=np.array(scores['moving' if arm=='C1' else 'native',100])
                assert np.isfinite(x).all()
                obs=x[ix.isin(selected)].mean(0)
                y=ref.query('flight==@chosen and end==100')[AXES].values
                assert y.shape==(1,6)
                np.testing.assert_allclose(obs,y[0],atol=2e-5,rtol=5e-4)
                maxerr=max(maxerr,float(abs(obs-y[0]).max()))
                total+=len(ix)
    # Check each disjoint period directly, independent of the sparse operator.
    interval=0.
    for n in [25,50,100]:
        for m in MODELS:
            for arm in ['C2','C3']:
                file=folder/f'{m}_{arm}_17_n{n}_state_1.npy'
                z=np.load(file,mmap_mode='r')
                errors=[]
                for i in selected:
                    chan=[]
                    for j,(tr,ch,lo,hi,it,alpha,dec) in enumerate(scorer.groups[i]):
                        sl=slice(3*j,3*j+3)
                        a=truth['avg'][i,it,sl].copy()
                        a[it==0]=z[i,0,sl]
                        q=a+(z[i,it+1,sl]-a)*alpha[:,None]
                        tau=tr['t'+ch][lo:hi]-dec
                        err=(q-tr['avg'+ch][lo:hi])**2
                        chan.append(np.stack([err[(tau>l)&(tau<=h+1e-10)].mean(0) for l,h in zip([0,.2,.5,1],[.2,.5,1,2])]))
                    errors.append(np.column_stack(chan))
                sub=df.query('model==@m and path==@arm and seed==17 and steps==@n and scope=="interval" and flight==@chosen')
                interval=max(interval,strict(np.mean(errors,0),sub.sort_values('end')[AXES]))
    result=dict(flight=chosen,sampled_window_runs=total,native_error=maxerr,forecast_error=interpolation,interval_error=interval)
    print(pop,result)
    dump(out/'native_check.json',result)

def independent(pop,partial=False):
    out=O/pop
    primary=pd.read_csv(out/'primary.csv')
    auto=pd.read_parquet(out/'auto.parquet')
    reset=pd.read_parquet(out/'reset.parquet')
    if not partial:
        new=pd.read_parquet(out/'new.parquet')
        harmonic=pd.read_parquet(out/'harmonics.parquet')
    flights=np.sort(auto.flight.unique());n=len(flights)
    counts=np.random.default_rng(17).multinomial(n,[1/n]*n,size=2000)
    idx=np.stack([np.repeat(np.arange(n),c) for c in counts])
    if not partial:
        key=['flight','axis','member']
        prev=pd.read_parquet(old(12)/'results'/pop/'e12_harmonics_flight.parquet')
        ref=prev.pivot(index=key,columns='order',values='amplitude_mae')
        observed=harmonic.query('label=="C1"').copy()
        observed['member']=observed.model+'_C1_'+observed.seed.astype(str)+'_n100'
        amp=observed.set_index(key,verify_integrity=True)[['amp1','amp2','amp3']]
        amp_error=strict(amp,ref.loc[amp.index,[1,2,3]])
        full=new.query('selection=="raw" and rd=="raw"').set_index(['flight','model','seed'],verify_integrity=True)
        actual=harmonic.query('label=="plus"').pivot(index=['flight','model','seed'],columns='axis',values='raw')
        raw_error=strict(full[AXES],actual.loc[full.index,AXES])
        dump(out/'harmonic_check.json',dict(archive_amplitude=amp_error,new_raw=raw_error))
    def means(frame,cols):
        rows=frame.set_index('flight',verify_integrity=True).loc[flights,cols].to_numpy()
        assert rows.shape==(n,len(cols))
        return np.vstack([rows.mean(0),rows[idx].mean(1)])
    def seedmean(frame,cols=AXES):
        return np.stack([means(frame[frame.seed==s],cols) for s in SEEDS])
    @lru_cache(None)
    def motion(m,p,nsteps,k,l=0,h=100):
        d=auto if k==100 else reset.query('k==1 and mode=="state"')
        scope='interval' if l else 'full'
        return seedmean(d.query('model==@m and path==@p and steps==@nsteps and scope==@scope and start==@l and end==@h'))
    values={}
    def add(fam,key,m,axis,x,**kwargs):
        hit=primary.query('family==@fam and axis==@axis and effect==@key and model==@m')
        for k,v in kwargs.items():hit=hit[hit[k]==v]
        assert len(hit)==1,(fam,key,m,axis)
        if isinstance(x,tuple):pooled,seeds=x
        else:pooled,seeds=x.mean(0),x[:,0]
        assert hit.index[0] not in values
        values[hit.index[0]]=(pooled,seeds)
    t,f=nets
    for j,axis in [(3,'p'),(4,'q')]:
        def gap(p,k):return (motion(f,p,100,k)-motion(t,p,100,k))[:,:,j]
        d1=gap('C1_avg',1)-gap('C2',1)
        d2=gap('C1_avg',100)-gap('C2',100)
        for k,d in [(1,d1),(100,d2)]:add('E19','D','interaction',axis,d,k=k)
        add('E19','rise','interaction',axis,d2-d1)
        if not partial:
            u={}
            for m in nets:
                plus=seedmean(new.query('model==@m and selection=="raw" and rd=="avg"'))[:,:,j]
                u[m]=motion(m,'C1_avg',100,100)[:,:,j]-plus
                add('E20','U',m,axis,u[m])
                add('E20','R',m,axis,plus-motion(m,'C2',100,100)[:,:,j])
                a,b=[seedmean(harmonic[(harmonic.model==m)&(harmonic.axis==axis)&(harmonic.label==label)],['fixed'])[:,:,0] for label in ['C1','plus']]
                add('harmonic','fixed_cost',m,axis,b-a)
            add('E20','U_interaction','interaction',axis,u[f]-u[t])
    for m in nets:
        def H(nsteps,k,l,h):
            scope='interval' if l else 'full'
            hold=means(auto.query('path=="slow_hold" and scope==@scope and start==@l and end==@h'),AXES)
            return (np.sqrt(motion(m,'C2',nsteps,k,l,h)/hold)-np.sqrt(motion(m,'C3',nsteps,k,l,h)/hold)).mean(2)
        a,b=[H(25,k,50,100)-H(25,k,0,25) for k in [100,1]]
        add('E21','late_minus_early',m,'score',a)
        add('E21','shift_interaction',m,'score',a-b)
        x,y=[H(s,100,0,100) for s in [25,100]]
        add('E21','abs_reduction',m,'score',(abs(x.mean(0))-abs(y.mean(0)),abs(x[:,0])-abs(y[:,0])))
    assert len(values)==len(primary)==(12 if partial else 26)
    errors={}
    for family,g in primary.groupby('family'):
        matrix=np.stack([values[i][0] for i in g.index])
        seeds=np.stack([values[i][1] for i in g.index])
        obs=matrix[:,0];draw=matrix[:,1:]
        sd=np.std(draw,axis=1,ddof=1)
        assert sd.min()>0
        crit=np.percentile((abs(draw.T-obs)/sd).max(1),95)
        ref=np.column_stack([obs,np.percentile(draw,[2.5,97.5],axis=1).T,seeds,obs-crit*sd,obs+crit*sd])
        errors[family]=strict(ref,g[['value','lo','hi','seed17','seed29','seed43','sim_lo','sim_hi']])
    print(pop,errors)
    dump(out/'statistics_check.json',errors)
if __name__=='__main__':
    if sys.argv[1]=='stats':
        for p in POPS:independent(p)
    else:
        verify_native(sys.argv[1],len(sys.argv)>2)
        if len(sys.argv)>2:independent(DEV,True)
