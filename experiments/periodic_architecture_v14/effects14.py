"""All arrays are fixed seed x (estimate, paired draws) x axis."""
from base14 import *
from functools import lru_cache
A,B=nets
pq=['p','q']
paths=['C1_avg','C2','C3']
group=AXES+['velocity','rate']
allmetrics=group+['score']
zones=[(0,100),(0,10),(10,25),(25,50),(50,100),(0,25)]
def grouped(x):
    return np.concatenate([x,x[:,:,:3].sum(2,keepdims=True),x[:,:,3:].sum(2,keepdims=True)],2)

class Analysis:
    def __init__(self,pop):
        self.pop=pop;self.out=O/pop
        self.fl=archive.roster(pop)[0]
        n=len(self.fl)
        self.w=np.vstack([np.ones(n),np.random.default_rng(17).multinomial(n,np.full(n,1/n),2000)])/n
        self.rows=[];self.families={}
        d=archive10(pop).query('scope in ["full","interval"]').rename(columns={'train_steps':'steps'})
        d['start']=(d.start*50).round().astype(int);d['end']=(d.horizon*50).round().astype(int)
        d=d.drop(columns=['variant','horizon']).assign(k=100,mode='state')
        d.to_parquet(self.out/'auto.parquet',index=False)
        self.base=d.query('model=="persistence"').set_index(['path','scope','start','end','flight'],verify_integrity=True).sort_index()
        reset=pd.read_parquet(self.out/'reset.parquet')
        auto=reset.query('k==100 and scope=="full"')
        y=['model','path','steps','seed','flight','end']
        ref=d.query('scope=="full"').set_index(y,verify_integrity=True)
        auto=auto.set_index(y,verify_integrity=True)
        self.autocheck=strict(auto[AXES],ref.loc[auto.index,AXES])
        combined=pd.concat([d.query('model!="persistence"'),reset.query('k<100 or scope=="inside"')])
        self.setdata(combined)
    def setdata(self,d):
        self.grid={}
        for keys,g in d.groupby(['model','path','steps','k','mode','scope','start','end']):
            index=pd.MultiIndex.from_product([SEEDS,self.fl],names=['seed','flight'])
            z=g.set_index(['seed','flight'],verify_integrity=True)[AXES].sort_index()
            assert z.index.equals(index),keys
            self.grid[keys]=z.values.reshape(3,len(self.fl),6)
    def draws(self,x):
        assert np.isfinite(x).all()
        return self.w@x
    def j(self,m,p,n=100,k=100,mode='state',zone=(0,100),inside=False):
        l,h=zone
        scope='inside' if inside else 'interval' if l else 'full'
        return self.draws(self.grid[m,p,n,k,'state' if k==100 else mode,scope,l,h])
    def perf(self,x,zone=(0,100),raw=False):
        l,h=zone
        ref=self.base.loc[('raw_hold' if raw else 'slow_hold','interval' if l else 'full',l,h),AXES]
        assert ref.index.tolist()==self.fl
        denom=np.sqrt(self.draws(ref.values))
        assert denom.min()>0
        return np.concatenate([np.sqrt(grouped(x)),(np.sqrt(x)/denom).mean(2,keepdims=True)],2)
    def record(self,stage,effect,x,axes=group,model='interaction',family='',primary=pq,seed_values=None,**tags):
        assert x.shape==(3,2001,len(axes)) and np.isfinite(x).all()
        values=x.mean(0)
        ci=np.quantile(values[1:],[.025,.975],axis=0)
        for i,axis in enumerate(axes):
            row=dict(stage=stage,effect=effect,model=model,axis=axis,value=values[0,i],lo=ci[0,i],hi=ci[1,i],
                     n=len(self.fl),**{f'seed{s}':(x[j,0,i] if seed_values is None else seed_values[j,i]) for j,s in enumerate(SEEDS)},**tags)
            if family and axis in primary:
                self.families.setdefault(family,[]).append((row,values[:,i]))
            self.rows.append(row)
    def ratio(self,stage,name,num,den,axes,positive=False,**kw):
        center=den.mean(0)
        lo,hi=np.quantile(center[1:],[.025,.975],axis=0)
        for i,axis in enumerate(axes):
            if (lo[i]>0 or (not positive and hi[i]<0)) and np.all(center[:,i]!=0):
                z=num[:,:,i].mean(0)/center[:,i]
                a,b=np.quantile(z[1:],[.025,.975])
                seed=np.divide(num[:,0,i],den[:,0,i],out=np.full(3,np.nan),where=den[:,0,i]!=0)
                self.rows.append(dict(stage=stage,effect=name,axis=axis,value=z[0],lo=a,hi=b,n=len(self.fl),
                    **{f'seed{s}':v for s,v in zip(SEEDS,seed)},**kw))
    def gap(self,stage,x,family='',**tags):
        for p in paths:
            self.record(stage,'G_'+p,x[B,p]-x[A,p],**tags)
        dd=[]
        for i,(p,q) in enumerate(zip(paths,paths[1:])):
            name=['B','B23'][i]
            b={m:x[m,p]-x[m,q] for m in nets}
            for m in nets:self.record(stage,name,b[m],model=m,**tags)
            delta=b[B]-b[A]
            strict(delta,(x[B,p]-x[A,p])-(x[B,q]-x[A,q]))
            self.record(stage,['D','D23'][i],delta,family='' if i else family,**tags)
            if stage=='E18' or stage=='E21':
                num=np.concatenate([delta[:,:,:6],delta[:,:,3:5].sum(2,keepdims=True)],2)
                self.ratio(stage,['share','share23'][i],num,delta[:,:,[6,6,6,7,7,7,7]],AXES+['p+q'],model='interaction',**tags)
            dd.append(delta)
        return dd[0]
    def e18(self):
        for m,p in itertools.product(MODELS,paths+['C1_raw']):
            self.record('E18','RMSE',self.perf(self.j(m,p),raw=p=='C1_raw'),allmetrics,model=m,path=p)
        self.gap('E18',{(m,p):grouped(self.j(m,p)) for m in nets for p in paths})
    def e19(self):
        d={}
        for mode in ['state','history']:
            for k in [1,5,10,25,50,100]:
                for end in [10,25,50,100,0]:
                    if not end and k<25:continue
                    x={(m,p):grouped(self.j(m,p,k=k,mode=mode,zone=(0,end or 100),inside=not end)) for m in nets for p in paths}
                    family='E19' if end==100 and k in [1,100] and mode=='state' else ''
                    d[mode,k,end]=self.gap('E19',x,family,mode=mode,k=k,end=end or 100,scope='full' if end else 'inside')
            self.record('E19','rise',d[mode,100,100]-d[mode,1,100],mode=mode,family='E19' if mode=='state' else '')
        for k in [1,5,10,25,50,100]:
            self.record('E19','history_minus_state',d['history',k,100]-d['state',k,100],k=k)
    def e21(self):
        for n in [25,50,100]:
            for zone in [(0,100),(50,100)]:
                x={(m,p):grouped(self.j(m,p,n,zone=zone)) for m in nets for p in paths}
                tags=dict(steps=n,start=zone[0],end=zone[1])
                d=self.gap('E21',x,**tags)
                for i,s in enumerate(SEEDS):
                    self.record('E21','D_without_'+str(s),np.repeat(np.delete(d,i,axis=0).mean(0,keepdims=True),3,axis=0),**tags)
        for m in MODELS:
            H={}
            for n in [25,50,100]:
                for arm in ['C2','C3']:
                    z=self.perf(self.j(m,arm,n))
                    peers=np.stack([self.perf(self.j(peer,arm,n))[:,:,-1].mean(0) for peer in MODELS])
                    rank=1+(peers<z[:,:,-1].mean(0)).sum(0)
                    per_seed=np.stack([self.perf(self.j(peer,arm,n))[:,0,-1] for peer in MODELS])
                    self.record('E21','rank',np.broadcast_to(rank[None,:,None],(3,2001,1)),['score'],model=m,path=arm,steps=n,
                                seed_values=(1+(per_seed<z[:,0,-1]).sum(0))[:,None])
                self.record('E21','C1_avg_minus_C2',self.perf(self.j(m,'C1_avg',n))-self.perf(self.j(m,'C2',n)),allmetrics,model=m,steps=n)
                for zone in zones:
                    for k in [1,100]:
                        a,b=[self.j(m,p,n,k,zone=zone) for p in paths[1:]]
                        def hybrid(z):return np.concatenate([z,self.perf(z,zone)[:,:,6:]],2)
                        H[n,k,zone]=hybrid(a)-hybrid(b)
                        tags=dict(model=m,steps=n,k=k,start=zone[0],end=zone[1])
                        self.record('E21','H',H[n,k,zone],allmetrics,**tags)
                        for p,z in zip(paths[1:],[a,b]):
                            self.record('E21','performance',self.perf(z,zone),allmetrics,path=p,**tags)
                    self.record('E21','H_auto_minus_local',H[n,100,zone]-H[n,1,zone],allmetrics,model=m,steps=n,start=zone[0],end=zone[1])
                for k in [1,100]:
                    H[n,k,'shift']=H[n,k,(50,100)]-H[n,k,(0,25)]
                    self.record('E21','late_minus_early',H[n,k,'shift'],allmetrics,model=m,steps=n,k=k,
                                family='E21' if m in nets and n==25 and k==100 else '',primary=['score'])
                self.record('E21','shift_interaction',H[n,100,'shift']-H[n,1,'shift'],allmetrics,model=m,steps=n,
                            family='E21' if m in nets and n==25 else '',primary=['score'])
            for n,t in [(25,50),(50,100),(25,100)]:
                for k,zone in itertools.product([1,100],zones+['shift']):
                    a,b=H[n,k,zone],H[t,k,zone]
                    tags=dict(model=m,steps=t,previous=n,k=k,start=-1 if zone=='shift' else zone[0],end=-1 if zone=='shift' else zone[1])
                    self.record('E21','H_change',b-a,allmetrics,**tags)
                    # Absolute value applies to the seed-averaged gap in each draw.
                    z=np.repeat((abs(a.mean(0))-abs(b.mean(0)))[None],3,0)
                    seed_values=abs(a[:,0])-abs(b[:,0])
                    fam='E21' if m in nets and k==100 and (n,t)==(25,100) and zone==(0,100) else ''
                    self.record('E21','abs_reduction',z,allmetrics,family=fam,seed_values=seed_values,primary=['score'],**tags)
    def e20(self):
        df=pd.read_parquet(self.out/'new.parquet')
        harm=pd.read_parquet(self.out/'harmonics.parquet')
        def block(d):
            g=d.set_index(['seed','flight'],verify_integrity=True).sort_index()
            assert g.index.equals(pd.MultiIndex.from_product([SEEDS,self.fl]))
            return self.draws(g[AXES].values.reshape(3,len(self.fl),6))
        for select in ['raw','joint','last']:
            U={}
            for m in nets:
                def new(sel,rd,m=m):
                    return block(df.query('model==@m and selection==@sel and rd==@rd'))
                before=new('original_last','avg') if select=='last' else self.j(m,'C1_avg')
                raw=new('original_last','raw') if select=='last' else self.j(m,'C1_raw')
                plus=new(select,'avg')
                tags=dict(model=m,selection=select)
                family='E20' if select=='raw' else ''
                U[m]=grouped(before-plus)
                self.record('E20','U',U[m],family=family,**tags)
                if select!='last':
                    delta=grouped(before-self.j(m,'C2'))
                    r=grouped(plus-self.j(m,'C2'))
                    strict(delta,U[m]+r)
                    self.record('E20','R',r,family=family,**tags)
                    self.ratio('E20','fraction',U[m],delta,group,positive=True,**tags)
                for rd,oldx,newx in [('AVG',before,plus),('RAW',raw,new(select,'raw'))]:
                    a,b=np.sqrt(grouped(oldx)),np.sqrt(grouped(newx))
                    for name,v in [('old',a),('new',b),('cost',b-a)]:
                        self.record('E20',rd+'_'+name,v,**tags)
                if select=='raw':
                    for term in ['total','slow','fixed','amp1','amp2','amp3']:
                        a,b=[block(harm[(harm.model==m)&(harm.label==label)].pivot(index=['seed','flight'],columns='axis',values=term).reset_index()) for label in ['C1','plus']]
                        for name,v in [('old',a),('new',b),('cost',b-a)]:
                            self.record('E20',term+'_'+name,v,AXES,family='harmonic' if term=='fixed' and name=='cost' else '',**tags)
            self.record('E20','U_interaction',U[B]-U[A],family=family,selection=select)
    def finish(self):
        for fam,records in self.families.items():
            assert len(records)==dict(E19=6,E20=10,harmonic=4,E21=6)[fam]
            rows,vals=zip(*records);a=np.stack(vals,1)
            sd=a[1:].std(0,ddof=1);good=np.ptp(a[1:],0)>0
            c=np.quantile(np.max(abs((a[1:,good]-a[0,good])/sd[good]),1),.95)
            for row,err,ok in zip(rows,c*sd,good):
                v=row['value']
                row.update(family=fam,sim_lo=v-err,sim_hi=v+err,critical=c,zero_sd=not ok,
                           stable=ok and abs(v)>err and all(v*row[f'seed{s}']>0 for s in SEEDS))
        d=pd.DataFrame(self.rows)
        d.loc[d.effect.str.startswith('D_without'),['seed17','seed29','seed43']]=np.nan
        keys=['stage','effect','axis','model','path','steps','previous','start','end','k','mode','scope']
        if 'selection' in d:keys.append('selection')
        assert not d.duplicated(keys).any()
        d.to_parquet(self.out/'effects.parquet',index=False)
        main=d[d.family.notna()]
        main.to_csv(self.out/'primary.csv',index=False)
        print(self.pop,len(d),self.autocheck)
        return main.assign(population=self.pop)
def analyze(pop,partial=False):
    obj=Analysis(pop)
    obj.e18();obj.e19();obj.e21()
    if not partial:obj.e20()
    return obj.finish()
if __name__=='__main__':
    if len(sys.argv)>1:analyze(DEV,True)
    else:pd.concat([analyze(pop) for pop in POPS]).to_csv(O/'hypotheses.csv',index=False)
