"""Paired fixed-prediction analysis, with day synchronized resampling."""
from common import (np,pd,model,score,here,local,old,cfg,data,pq,xy,reuse,json)
from fit import normal,oracle

def read_scores():
    m,y,past_u,past,angle=data()
    t=score.boundaries(np.column_stack([past[:,25,0],angle])[:,:,None])
    days=sorted(m.date.unique())
    folds=m.groupby('date').fold.first().values
    checks=json.loads((local/'verified.json').read_text())
    dest=local/'fits'
    checks.update(json.loads((dest/'complete.json').read_text()))
    errors=np.load(dest/'theta.npy')-angle
    w=model.weights(m)
    phase={'ms':np.arange(20,1001,20)}
    for h in [1,2]:
        z=np.exp(1j*h*errors)
        phase[f'mae{h}']=w@abs(np.angle(z))
        phase[f'bias{h}']=np.angle(w@z)
        phase[f'length{h}']=abs(w@z)
    pd.DataFrame(phase).to_csv(here/'phase.csv',index=False,float_format='%.10g')
    risk={}
    for path,keys in [(old/'locked.npz',reuse),(dest/'normal.npz',normal),(dest/'oracle.npz',oracle)]:
        with np.load(path) as z:
            for key,labels in keys.items():
                cols=[model.axes.index(a) for a in labels]
                p=z[key]
                if p.shape[-1]==6:
                    p=p[:,:,cols]
                err=y[:,26:,2:][:,:,cols]-p
                assert np.isfinite(err).all()
                v=score.aggregate(m,err,t,checks)
                # Independently score a complete evaluation day by flight.
                sub=m[m.date==days[0]]
                manual=np.mean([np.mean(err[g.index,25:]**2,axis=(0,1))
                                for _,g in sub.groupby('flight')],axis=0)
                score.check(checks,'subset',manual-v[0,3])
                risk[key]={a:v[:,:,i] for i,a in enumerate(labels)}
                if 'vx' in labels:
                    risk[key]['xy']=risk[key]['vx']+risk[key]['vy']
    return days,folds,risk,checks

def comparisons(r,checks):
    # Yield each risk and effect with its denominator where defined.
    def get(name):
        return r[name][axis]
    for e in ['ridge','rbf']:
        for axis in model.axes+['xy']:
            key=('A',e,axis)
            br,l,h,j,bl,bh,both=[get(e+'_'+x) for x in
                ['main_BR','BRL','BRH','main_BLHR','main_BL','main_BH','main_BLH']]
            for name,v in zip(['BR','BRL','BRH','BLHR','BL','BH','BLH'],[br,l,h,j,bl,bh,both]):
                yield key,name,v,None
            for name,x,y in [('GH',l,j),('GL',h,j),('H',br,h),('L',br,l),
                             ('joint',br,j),('VH',bl,both),('VL',bh,both)]:
                yield key,name,x-y,x
            interaction=(l-j)-(br-h)
            score.check(checks,'interaction',interaction-((h-j)-(br-l)))
            score.check(checks,'joint',(br-j)-(br-l)-(l-j))
            yield key,'I',interaction,None
            yield key,'GH-VH',(l-j)-(bl-both),None
            yield key,'GL-VL',(h-j)-(bh-both),None
    for axis in pq:
        for mode in ['fixed','refit','ref']:
            key=('B',mode,axis)
            cells={}
            for bits in ['00','01','10','11']+(['held'] if mode=='ref' else []):
                def value(arm):
                    if bits=='held':
                        return get('ridge_held_'+arm)
                    if mode=='ref':
                        main=bits=='11'
                    else:
                        main=bits=='00' or (bits=='01' and arm=='BL')
                    if mode!='ref' and bits=='11' and arm=='BL':
                        return get(mode+'10_BL')
                    return get(('ridge_main' if main else mode+bits)+'_'+arm)
                l,j=value('BL'),value('BLH')
                cells[bits]=[l,j,l-j]
                for name,x in zip(['BL','BLH','VH'],cells[bits]):
                    yield key,name+bits,x,l if name=='VH' else None
            for i,name in enumerate(['BL','BLH','VH']):
                a,b,c,d=[cells[k][i] for k in ['00','01','10','11']]
                for tag,x,y in [('01-00',b,a),('10-00',c,a),('11-00',d,a),
                                ('11-10',d,c),('11-01',d,b)]:
                    yield key,name+tag,x-y,None
                yield key,name+'I',(d-c)-(b-a),None
                if mode=='ref':
                    yield key,name+'held-00',cells['held'][i]-a,None
                    yield key,name+'11-held',d-cells['held'][i],None
                if mode!='ref' and i==0:
                    assert np.array_equal(a,b) and np.array_equal(c,d)
    for axis in pq+xy+['xy']:
        key=('C','ridge',axis)
        group=axis if axis in pq else 'xy'
        empty=get('ridge_main_'+('BL' if axis in pq else 'BH'))
        full=get('ridge_main_BLH')
        yield key,'empty',empty,None
        yield key,'full',full,None
        yield key,'joint',empty-full,empty
        for side in ['own','other']:
            part=get('src'+group+'_'+side)
            yield key,side,part,None
            yield key,'empty-'+side,empty-part,empty
            yield key,side+'-full',part-full,part

def summarize(days,folds,risk,checks):
    draws=np.random.default_rng(cfg['seed']).integers(12,size=(cfg['draws'],12))
    boot=np.eye(12)[draws].mean(1)
    rows=[]
    for (case,method,axis),name,v,left in comparisons(risk,checks):
        score.check(checks,'energy',v[:,3]-v[:,7]-v[:,8])
        d=v[:12]
        mean=d.mean(0)
        omit=(d.sum(0)-d)/11
        byfold=[d[folds==f].mean(0) for f in range(3)]
        samples=boot@d
        ci=np.percentile(samples,[2.5,97.5],axis=0)
        for i,period in enumerate(score.bands):
            extra=[None,None]
            if case=='A' and period=='far' and [name,axis] in cfg['primary']:
                extra=np.percentile(samples[:,i],cfg['tails'])
                score.check(checks,'bootstrap',extra-np.percentile(d[draws,i].mean(1),cfg['tails']))
            pct=None
            if left is not None and i<len(score.periods):
                pct=100*mean[i]/left[:12,i].mean()
            rows.append([case,method,axis,name,period,mean[i],pct,*ci[:,i],*extra,
                         *(f[i] for f in byfold),(d[:,i]>0).sum(),(v[12:,i]>0).sum(),
                         omit[:,i].min(),omit[:,i].max(),*d[:,i]])
    frame=pd.DataFrame(rows,columns='case method axis item period mean pct lo hi lo9833 hi9833 f0 f1 f2 pos12 pos73 min11 max11'.split()+days)
    assert not frame.duplicated(list(frame)[:5]).any()
    primary=frame[frame.lo9833.notna()].copy()
    assert len(primary)==6
    cols=['lo9833','hi9833','f0','f1','f2','min11','max11']
    for _,g in primary.groupby(['axis','item']):
        assert len(g)==2
        primary.loc[g.index,'stable']=bool((g[cols]>0).all().all() or (g[cols]<0).all().all())
    primary.to_csv(here/'primary.csv',index=False,float_format='%.12g')
    for case,g in frame.groupby('case'):
        for tag,z in [('steps',g[g.period.str.isdigit()]),('bands',g[~g.period.str.isdigit()])]:
            z.drop(columns=['lo9833','hi9833']).to_csv(here/f'{case}_{tag}.csv.gz',
                compression={'method':'gzip','mtime':0},index=False,float_format='%.10g')
    pd.Series(checks,name='max_abs').rename_axis('check').to_csv(here/'checks.csv')

if __name__=='__main__':
    summarize(*read_scores())
