"""Reads only frozen predictions. All paired comparisons use the same day draws."""
import os
import numpy as np
import pandas as pd
from assets import local,here,config,table
from model import weights,axes,core

parts=['all','near','mid','far','end','first','second','bias','centered']
changes=[(2,1),(3,2),(3,1),(6,5)]
periods=parts+[str(k) for k in range(20,1001,20)]
bands=periods+[parts[a]+'-'+parts[b] for a,b in changes]
pq=['p','q']
primary=[('VH','p','mid-near'),('VH','p','far-mid'),('VH','q','far'),('VL','xy','far')]

def check(checks,key,value):
    gap=np.max(np.abs(value))
    assert gap<=1e-8,(key,gap)
    checks[key]=max(checks.get(key,0),gap)

def boundaries(ph):
    p=np.unwrap(ph[:,:,0])-ph[:,:1,0]
    assert ((np.diff(p)>0)&(np.diff(p)<np.pi)).all() and (p[:,-1]>=4*np.pi).all()
    return np.array([[1,*np.interp([2*np.pi,4*np.pi],x,np.arange(51))] for x in p])

def beat(err,lo,hi,checks):
    grid=np.arange(1,51)
    t=np.clip(grid,lo[:,None],hi[:,None])
    j=np.maximum(2,np.ceil(t).astype(int))
    v=np.arange(len(t))[:,None]
    r=err[v,j-2]+(t-j+1)[:,:,None]*(err[v,j-1]-err[v,j-2])
    val=np.trapz(r*r,t[:,:,None],axis=1)/(hi-lo)[:,None]
    for i in range(0,len(err),317):
        times=np.unique(t[i])
        z=np.array([np.interp(times,grid,col) for col in err[i].T])
        check(checks,'integral',np.trapz(z*z,times)/(hi[i]-lo[i])-val[i])
    return val

def aggregate(meta,err,t,checks):
    sq=err**2
    far=err[:,25:]
    vals=[sq.mean(1),sq[:,:10].mean(1),sq[:,10:25].mean(1),sq[:,25:].mean(1),sq[:,-1],
          beat(err,t[:,0],t[:,1],checks),beat(err,t[:,1],t[:,2],checks),
          far.mean(1)**2,((far-far.mean(1,keepdims=True))**2).mean(1)]
    check(checks,'far_energy',vals[3]-vals[7]-vals[8])
    data=np.concatenate([np.stack(vals,1),sq],axis=1)
    flat=pd.DataFrame(data.reshape(len(err),-1),index=meta.index)
    fl=flat.groupby([meta.date,meta.flight]).mean()
    day=fl.groupby(level=0).mean()
    assert len(day)==12 and list(day.index)==sorted(meta.date.unique())
    check(checks,'weighting',day.mean().values-weights(meta)@flat.values)
    z=np.vstack([day.values,fl.values]).reshape(-1,len(periods),err.shape[-1])
    return np.concatenate([z,np.stack([z[:,a]-z[:,b] for a,b in changes],1)],1)

def contrasts(method,case,risks):
    def pairs(data,items):
        for name,left,right in items:
            yield name,data[left]-data[right],data[left]
    if case=='old':
        yield from pairs(risks,[('new','BLO','BLHO'),('old','BLH','BLHO'),
                                ('replace','BLO','BLH'),('recent','BL','BLH')])
        return
    if case=='form':
        yield 'rotation',risks['static']-risks['BLH'],risks['static']
        yield 'quadrature',risks['inphase']-risks['BLH'][:,:,[3,4]],risks['inphase']
        yield 'inphaseH',risks['BL'][:,:,[3,4]]-risks['inphase'],risks['BL'][:,:,[3,4]]
        return
    yield from pairs(risks,[('VH','BL','BLH'),('VL','BH','BLH')])
    if case!='main':
        return
    yield from pairs(risks,[('H','B','BH'),('L','B','BL'),('joint','B','BLH'),
        ('P','C','CP'),('clock','CP','B'),('raw','B','BR'),('extra','BLH','BLHR'),
        ('vsRaw','BR','BLH')])
    b,l,h,j=[risks[k] for k in core]
    yield 'I',l+h-b-j,None
    yield 'VH-VL',l-h,None

def compare(risks,checks):
    for (method,case),r in risks.items():
        base=risks[method,'main']
        if case in ('short','form'):
            r={**base,**r}
        fixed=(r['BL'] if case=='old' else r['B'])[:12,0].mean(0)
        items=list(contrasts(method,case,r))
        if case=='main':
            z={k:v for k,v,_ in items}
            check(checks,'interaction_H',z['VH']-z['H']-z['I'])
            check(checks,'interaction_L',z['VL']-z['L']-z['I'])
            check(checks,'joint',z['joint']-z['VH']-z['L'])
            for name in ['VH','VL']:
                check(checks,'effect_energy',z[name][:,3]-z[name][:,7]-z[name][:,8])
        if case in ['weak','strong','held','short']:
            for tag,right in [('VH','BL'),('VL','BH')]:
                items.append(('change_'+tag,r[right]-r['BLH']-base[right]+base['BLH'],None))
        for name,val,left in items:
            short=val.shape[-1]==2
            scale=fixed[[3,4]] if short and len(fixed)>2 else fixed
            raw=val.transpose(2,1,0)
            scaled=raw/scale[:,None,None]
            labels=pq if short else axes
            for i,axis in enumerate(labels):
                ref=left[:12,:,i].mean(0) if left is not None else None
                yield (method,case,name,axis),raw[i],scaled[i],ref
            if not short and name=='VL':
                xy=raw[:2].sum(0)
                yield (method,case,name,'xy'),xy,xy/scale[:2].sum(),left[:12,:,:2].sum(2).mean(0)
            if name in ['VH','VL','VH-VL','new','old','replace','recent']:
                a,b=map(labels.index,pq)
                yield (method,case,name,'q-p'),raw[b]-raw[a],scaled[b]-scaled[a],None

def summarize(risks,days,folds,checks):
    draws=np.random.default_rng(config['seed']).integers(12,size=(config['draws'],12))
    boot=np.eye(12)[draws].mean(1)
    rows=[]
    daily=[]
    for key,raw,scaled,left in compare(risks,checks):
        method,case,name,axis=key
        for unit,val in [('raw',raw),('scaled',scaled)]:
            d=val[:,:12]
            mean=d.mean(1)
            omit=(d.sum(1,keepdims=True)-d)/11
            byfold=np.stack([d[:,folds==i].mean(1) for i in range(3)],1)
            ci=np.percentile(d@boot.T,[2.5,97.5],axis=1)
            for i,period in enumerate(bands):
                main=case=='main' and (name,axis,period) in primary
                extra=[None,None]
                if main:
                    extra=np.percentile(d[i]@boot.T,[.625,99.375])
                    check(checks,'resample',extra-np.percentile(d[i][draws].mean(1),[.625,99.375]))
                pct=None
                if left is not None and i<len(periods) and left[i]>0:
                    pct=100*raw[i,:12].mean()/left[i]
                label=[*key,period,unit]
                rows.append([*label,mean[i],*ci[:,i],*extra,*byfold[i],(d[i]>0).sum(),
                    (val[i,12:]>0).sum(),val.shape[1]-12,omit[i].min(),omit[i].max(),pct])
                if i<len(parts) or i>=len(periods) or (unit=='raw' and case in ['main','old']):
                    daily.append([*label,*d[i]])
    cols='method case effect axis period unit'.split()
    df=pd.DataFrame(rows,columns=cols+'mean lo95 hi95 lo9875 hi9875 fold0 fold1 fold2 positive_days positive_flights flights omit_min omit_max pct_left'.split())
    detail=pd.DataFrame(daily,columns=cols+list(days))
    for tag,frame in [('effects',df),('paired',detail)]:
        for case,mask in [('main',frame.case=='main'),('old',frame.case=='old'),('sensitivity',~frame.case.isin(['main','old']))]:
            if mask.any():
                frame[mask].to_csv(here/f'{tag}_{case}.csv',index=False,float_format='%.12g')
    main=df[df.lo9875.notna()].copy()
    assert len(main)==16
    main.to_csv(here/'primary.csv',index=False,float_format='%.12g')
    return df

def plot(df):
    os.environ['MPLCONFIGDIR']=str(local/'mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for case,labels,effects in [('main',axes,['VH','VL']),('old',pq,['new','old','replace','recent'])]:
        d=df[(df.case==case)&(df.unit=='scaled')&df.period.str.isdigit()]
        if d.empty:
            continue
        fig,ax=plt.subplots(len(labels)//2,2,figsize=(12,3.2*(len(labels)//2)+1),squeeze=False,layout='constrained')
        for axis,panel in zip(labels,ax.flat):
            panel.axhline(0,color='.5',lw=.8)
            for edge in (210,510):
                panel.axvline(edge,color='.8',lw=.7)
            for method,ls in [('ridge','-'),('rbf','--')]:
                for name,color in zip(effects,['#007174','#be481f','#6f50ae','#b77d07']):
                    s=d[(d.axis==axis)&(d.method==method)&(d.effect==name)]
                    assert len(s)==50
                    panel.plot(s.period.astype(int),100*s['mean'],ls,color=color,label=method+' '+name)
            panel.set_title(axis)
            panel.grid(axis='y',alpha=.15)
        fig.supxlabel('Lead time (ms)')
        fig.supylabel('MSE gain / full-horizon '+('B' if case=='main' else 'BL')+' MSE (%)')
        fig.legend(*ax[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=4)
        fig.savefig(here/(case+'.png'),dpi=170)
        plt.close(fig)

def score(m,y,ph,checks):
    t=boundaries(ph[:,25:])
    days=np.sort(m.date.unique())
    folds=m.groupby('date').fold.first().values
    risks={}
    rows=[]
    with np.load(local/'locked.npz') as z:
        for key in ['hold_main_hold',*z.files]:
            method,case,arm=key.split('_')
            a=np.broadcast_to(y[:,25:26,2:],y[:,26:,2:].shape) if method=='hold' else z[key]
            mask=np.isfinite(a[:,0,0])
            two=a.shape[-1]==2
            err=y[mask,26:,5:7] if two else y[mask,26:,2:]
            values=aggregate(m[mask],err-a[mask],t[mask],checks)
            if method!='hold':
                risks.setdefault((method,case),{})[arm]=values
            for j,axis in enumerate(pq if two else axes):
                for i,period in enumerate(periods):
                    daily=values[:12,i,j]
                    rows.append([method,case,arm,axis,period,daily.mean(),np.sqrt(daily.mean()),*daily])
    frame=pd.DataFrame(rows,columns='method case arm axis period mse rmse'.split()+list(days))
    frame.to_csv(here/'risk.csv',index=False,float_format='%.12g')
    ref=table('mission_p1_horizon_1a','risk')
    ref=ref[(ref.support=='TS')&(ref.arm=='A')&(ref.period=='all')]
    assert len(ref)==2
    ref[['axis','mse','rmse']].to_csv(here/'template.csv',index=False)
    plot(summarize(risks,days,folds,checks))
