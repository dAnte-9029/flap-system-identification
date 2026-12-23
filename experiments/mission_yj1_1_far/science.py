from checks import *
from itertools import combinations
bands={'near':(0,10),'220-500':(10,25),'520-1000':(25,50),'760-1000':(37,50),
       **{str(i*20):(i-1,i) for i in range(1,51)}}
cols=evaluation.METRICS[:14]+['integral','net_after500']
keys=['model','seed','fold','date']
axes=cols[:8]+['speed','rate','horizontal']
terms=['M','anchor','drift','cross','mean2','centered','resA','resB']

def components(e):
    a=e[:,24:25]
    x=e[:,25:]
    b=x.mean(1,keepdims=True)
    m,A,D,C,B,R=[z.mean((0,1)) for z in (x*x,a*a,(x-a)**2,2*a*(b-a),b*b,(x-b)**2)]
    arr=np.array([m,A,D,C,B,R,m-A-D-C,m-B-R])
    assert abs(arr[-2:]).max()<1e-9
    return np.column_stack([arr,arr[:,2:5].sum(1),arr[:,5:].sum(1),arr[:,2:4].sum(1)]).T

def directions(e,y):
    v=y[:,25:,2:4].astype(float)
    u=np.linalg.norm(v,axis=2)
    d=v/np.where(u==0,1,u)[:,:,None]
    d[u==0]=[1,0]
    x=e[:,25:,2:4]
    t=(d*x).sum(2)**2
    n=(d[:,:,0]*x[:,:,1]-d[:,:,1]*x[:,:,0])**2
    total=(x*x).sum(2)
    assert abs(t+n-total).max()<1e-10
    for name,mask in [('all',u>=0),('low',u<1),('regular',u>=1)]:
        yield name,mask.mean(),*(z[mask].mean() if mask.any() else np.nan for z in (t,n,total,t+n-total))

def reduce(b,r,baseline):
    scores,energy,proj,mix=[],[],[],[]
    for f in range(3):
        ix=np.flatnonzero(r.fold==f)
        groups=r.iloc[ix].groupby(['date','flight']).indices
        assert np.array_equal(np.sort(np.concatenate(list(groups.values()))),np.arange(len(ix)))
        models=['wide'] if baseline else ['far','Full','P2','wide']
        pred={(a,s):prediction(a,f,s,ix) for a in models for s in seeds}
        if baseline:
            for a in ['Full','P2','P0']:
                for s in (seeds if a!='P0' else [17]): prediction(a,f,s,ix)
        else:
            pred['P0',17]=prediction('P0',f,17,ix)
        for (day,flight),ii in groups.items():
            ids=ix[ii]
            obs=b['y'][ids,25:]
            y=obs[:,1:]
            local={k:x[ii] for k,x in pred.items()}
            pairs={}
            if not baseline:
                for s in seeds: pairs['B4',s]=(('Full',s),('wide',s))
                for s,t in combinations(seeds,2):
                    for name,a,c in [('WW','wide','wide'),('FW','Full','wide'),('WF','wide','Full')]:
                        pairs[name,100*s+t]=((a,s),(c,t))
                for k,(a,c) in pairs.items():local[k]=(local[a]+local[c])*.5
            err={k:p.astype(float)-y for k,p in local.items()}
            for (name,s),p in local.items():
                if not baseline and name=='wide':continue
                e=err[name,s]
                tag=(name,s,f,day,flight)
                main=name in ('wide','far','B4')
                use=bands if main else {k:bands[k] for k in ('520-1000','760-1000','1000')}
                result=evaluation.evaluate(p,obs,b['pos'][ids],b['psi'][ids],use)
                cum=.02*e[:,:,2:5].cumsum(1)
                net=cum-cum[:,24:25]
                for k,(i,j) in use.items():
                    val=result[k][:14]
                    if k in ('520-1000','1000'):
                        test=np.mean(e[:,i:j]**2,(0,1))
                        np.testing.assert_allclose(val[:10],np.sqrt([*test,test[2:5].sum(),test[5:].sum()]),atol=1e-6,rtol=1e-6)
                    rms=lambda x:np.sqrt(np.mean(np.sum(x[:,i:j]**2,2)))
                    scores.append((*tag,k,*val,rms(cum),rms(net) if i>=25 else np.nan))
                comp=components(e)
                for axis,row in zip(axes,comp):energy.append((*tag,axis,*row))
                if name in ('wide','far'):
                    for line in directions(e,y):proj.append((*tag,*line))
                if (name,s) in pairs:
                    a,c=pairs[name,s]
                    x,z=err[a],err[c]
                    gain=components(x-z)/4
                    avg=(components(x)+components(z))/2
                    residual=components((x+z)/2)-avg+gain
                    assert abs(residual).max()<1e-9
                    for axis,g,h,u,l in zip(axes,gain,avg,residual,comp):
                        mix.append((*tag,axis,g[0],g[4],g[5],abs(u).max(),abs(l-h+g).max()))
    unit=keys+['flight']
    for file,items,labels,group in [
        ('daily',scores,cols,'band'),('energy',energy,terms,'axis'),
        ('projection',proj,['coverage','tangent','normal','total','residual'],'speed_bin'),
        ('mix',mix,['gain','mean_gain','centered_gain','identity','float32_diff'],'axis')]:
        if items:
            frame=pd.DataFrame(items,columns=unit+[group]+labels)
            d=frame.groupby(keys+[group])[labels].mean().reset_index()
            d.to_csv(LOCAL/(file+str(int(baseline))+'.csv'),index=False)
            if baseline and file=='daily':
                ref=pd.read_csv(V20/'seed_scores.csv').query("split=='train' and arm=='wide'")
                common=cols[:14]
                z=d.groupby(['band','seed'])[common].mean().drop('760-1000')
                delta=z-ref.set_index(['band','seed']).loc[z.index,common]
                assert np.isfinite(delta).all().all() and delta.abs().max().max()<=1e-5
                delta.to_csv(HERE/'replay_scores.csv')
                np.testing.assert_allclose(z.groupby(level=0).mean().loc[['520-1000','1000'],['speed','rate']],
                    [[.46194839,.57149431],[.59652131,.59502924]],rtol=0,atol=1e-5)
