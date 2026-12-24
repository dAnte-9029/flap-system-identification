"""Paired contrasts of hierarchical mean squared errors."""
import numpy as np
import pandas as pd
from assets import local
from score import masks, ms

draws=np.random.default_rng(20261224).integers(12,size=(4000,12))
boot=np.eye(12)[draws].mean(1)
axes=['p','q']
ranges=['all','near','mid','far','end','first','second']+[b+'_'+s for b in ('first','second') for s in ('trend','sync','rest')]
periods=[*ranges,*map(str,ms)]

def aggregate(group,mask,data,d):
    tags=list('ABCDEU')
    if group!='TS':
        tags+=['BX','EX']
    if group=='TSXL':
        tags+=['BL','EL','Jself','JX','JL']
    idx=[list(data['arms']).index(t) for t in tags]
    values=np.concatenate([np.stack([data[k] for k in ranges],1),data['steps']],1)[mask][:,:,idx]
    meta=d[mask]
    flat=pd.DataFrame(values.reshape(len(meta),-1),index=meta.index)
    fl=flat.groupby([meta.date,meta.fold,meta.flight]).mean()
    day=fl.groupby(level=[0,1]).mean()
    assert len(day)==12 and day.index.is_monotonic_increasing
    dims=values.shape[1:]
    daily=day.values.reshape(-1,*dims)
    flights=fl.values.reshape(-1,*dims)
    fixed=daily[:,0,0,:,0].mean(0)
    dates=day.index.get_level_values(0).to_numpy()
    folds=day.index.get_level_values(1).to_numpy()
    key=pd.MultiIndex.from_product([dates,periods,tags,axes],names=['date','period','arm','axis'])
    report=pd.DataFrame(daily.reshape(-1,3),index=key,columns=['mse','ev','vv']).reset_index()
    report['fold']=report.date.map(dict(zip(dates,folds)))
    report['support']=group
    macro=report.groupby(['support','period','arm','axis'],sort=False)[['mse','ev','vv']].mean().reset_index()
    macro['rmse']=np.sqrt(macro.mse)
    contrasts=[('A',arm) for arm in tags[1:]]+[('D','E'),('D','U')]
    for t in ['X','L']:
        for arm in ['B','E','J']:
            if arm+t in tags:
                contrasts.append((arm+t,arm if arm!='J' else 'Jself'))
    records=[]
    dayrows=[]
    for left,right in contrasts:
        def diff(v):
            a=v[:,:,tags.index(left),:,0]-v[:,:,tags.index(right),:,0]
            return np.concatenate([a,np.stack([a[:,3]-a[:,1],a[:,6]-a[:,5]],1)],1)
        delta,perflight=diff(daily),diff(flights)
        for unit in ['raw','scaled']:
            def expand(x):
                a=x if unit=='raw' else x/fixed
                return np.concatenate([a,a[:,:,1:]-a[:,:,:1]],2)
            b,g=expand(delta),expand(perflight)
            shape=b.shape[1:]
            ci=np.percentile(boot@b.reshape(12,-1),[2.5,97.5],axis=0).reshape(2,*shape)
            if group=='TS' and (left,right)==('D','E') and unit=='raw':
                ci[:,0,:2]=np.percentile(boot@b[:,0,:2],[1.25,98.75],axis=0)
            omit=(b.sum(0)-b)/11
            byfold=np.stack([b[folds==f].mean(0) for f in range(3)])
            for i,period in enumerate([*periods,'far-near','second-first']):
                for j,axis in enumerate(['p','q','q-p']):
                    main=group=='TS' and (left,right)==('D','E') and unit=='raw' and i==0 and j<2
                    lo,hi=ci[:,i,j]
                    ff=byfold[:,i,j]
                    oo=omit[:,i,j]
                    stable=(lo>0 and ff.min()>0 and oo.min()>=0) or (hi<0 and ff.max()<0 and oo.max()<=0)
                    cols=[group,left+'-'+right,period,axis,unit]
                    records.append([*cols,b[:,i,j].mean(),lo,hi,97.5 if main else 95,*ff,
                                    (b[:,i,j]>0).sum(),(g[:,i,j]>0).sum(),len(g),oo.min(),oo.max(),
                                    stable if main else None])
                    if period in ranges+['far-near','second-first']:
                        dayrows.extend([*cols,dt,f,v,o] for dt,f,v,o in zip(dates,folds,b[:,i,j],oo))
    return report,macro,pd.DataFrame(records,columns='support diff period axis unit mean lo hi pct fold0 fold1 fold2 pos_days pos_flights flights omit_min omit_max stable'.split()),pd.DataFrame(dayrows,columns='support diff period axis unit date fold value omit'.split())

if __name__=='__main__':
    data=dict(np.load(local/'scores.npz'))
    d=pd.read_csv(local/'d.csv')
    tables=[aggregate(k,m,data,d) for k,m in masks().items()]
    for name,frames in zip(['daily','risk','contrasts','paired'],zip(*tables)):
        frame=pd.concat(frames,ignore_index=True)
        frame.to_csv(name+'.csv',index=False,float_format='%.12g')
