"""Fit only the additions. Target index is 26+k for zero-based k."""
from common import np,model,assets,cfg,local,old,data,json,pq,xy
import multiprocessing as mp
from scipy.linalg import solve

normal={e+'_'+a:model.axes for e in ['ridge','rbf'] for a in ['BRL','BRH']}
normal.update({'ref'+bits+'_'+a:pq for bits in ['00','01','10'] for a in ['BL','BLH']})
normal.update({'src'+group+'_'+side:labels for group,labels in
               [('p',['p']),('q',['q']),('xy',xy)] for side in ['own','other']})
oracle={mode+bits+'_'+arm:pq for mode in ['fixed','refit']
        for bits in ['01','10','11'] for arm in (['BLH'] if bits!='10' else ['BL','BLH'])}

def cat(*blocks):
    return np.column_stack([a.reshape(len(a),-1) for a in blocks])

def base(y,u,ph,c,k,direct,drive):
    # P2 sees only its own thrust path. Drop the entire reference block
    # from features() and attach only the direct path allowed in this cell.
    _,_,b,t=model.features(y[:,:26],u[:,:27+k],ph[:,:26],c,k,held=not drive)
    return cat(b[:,:8],u[:,:27+k if direct else 27],b[:,89+3*k:]),t

def phase_cells(b,a,t,angle):
    h=model.rotate(a[:,2:],t)
    measured=model.rotate(a[:,2:],angle)
    changed=b.copy()
    changed[:,-80:-76]=assets.B(angle)
    bl=cat(b,a[:,:2])
    alt=cat(changed,a[:,:2])
    return {'00_BL':bl,'00_BLH':cat(bl,h),'01_BLH':cat(bl,measured),
            '10_BL':alt,'10_BLH':cat(alt,h),'11_BLH':cat(alt,measured)}

def source(a,h,b,group):
    own={'p':[5],'q':[6],'xy':[2,3]}[group]
    other=np.setdiff1d(np.arange(8),own)
    fixed,part=(h,a[:,:2]) if group=='xy' else (a[:,:2],h)
    return [cat(b,fixed,part[:,:,s]) for s in [own,other]]

def recover(x,i,j,w,target,ref):
    keep=np.ptp(x[i],axis=0)>0
    tr=x[i][:,keep]
    mu=w@tr
    sd=np.sqrt(w@(tr-mu)**2)
    z=(tr-mu)/sd
    mean=w@target
    gram=(z.T*w)@z
    gram.flat[::len(gram)+1]+=cfg['ridge']
    beta=solve(gram,z.T@(w[:,None]*(target-mean)),assume_a='pos')
    def evaluate(rows):
        return mean+((rows[:,keep]-mu)/sd)@beta
    gap=abs(evaluate(x[j])-ref).max()
    assert gap<=1e-8,gap
    return evaluate,gap

def one(task):
    f,k=task
    i,j=np.flatnonzero(m.fold.values!=f),np.flatnonzero(m.fold.values==f)
    assert m.iloc[i].date.nunique()==8 and m.iloc[j].date.nunique()==4
    assert not set(m.iloc[i].flight)&set(m.iloc[j].flight)
    w=model.weights(m.iloc[i])
    origin=y[:,25,2:]
    target=y[i,26+k,2:]-origin[i]
    args=y[:,:26],u[:,:27+k],past,clocks[f],k
    b,t=base(*args,True,True)
    h=model.rotate(coef[:,2:],t)
    out={}
    def fit(name,x,method='ridge'):
        cols=[model.axes.index(a) for a in (normal|oracle)[name]]
        pred=model.predict(x,i,j,w,target[:,cols],method,cfg[method])
        out[name]=pred+origin[j][:,cols]
    for arm,block in [('BRL',coef[:,:2]),('BRH',h)]:
        x=cat(b,y[:,:25],block)
        for method in ['ridge','rbf']:
            fit(method+'_'+arm,x,method)
    for group in ['p','q','xy']:
        for side,x in zip(['own','other'],source(coef,h,b,group)):
            fit('src'+group+'_'+side,x)
    for bits in ['00','01','10']:
        bb,theta=base(*args,*(v=='1' for v in bits))
        bl=cat(bb,coef[:,:2])
        fit('ref'+bits+'_BL',bl)
        fit('ref'+bits+'_BLH',cat(bl,model.rotate(coef[:,2:],theta)))
    assert set(out)==set(normal)
    # Only this block receives the future measured angle.
    cells=phase_cells(b,coef,t,angle[:,k])
    gaps=[]
    for arm in ['BL','BLH']:
        evaluate,gap=recover(cells['00_'+arm],i,j,w,target[:,3:5],
                             locked[arm][j,k]-origin[j,3:5])
        gaps.append(gap)
        for key,x in cells.items():
            if key.startswith('00') or key.split('_')[1]!=arm:
                continue
            out['fixed'+key]=evaluate(x[j])+origin[j,3:5]
            fit('refit'+key,x)
    assert set(out)==set(normal)|set(oracle)
    return k,j,t[j],out,max(gaps)

if __name__=='__main__':
    assert (local/'verified.json').is_file()
    m,y,u,past,angle=data()
    clocks=json.loads((assets.prior/'clock.json').read_text())
    coef=np.load(old/'history.npz')['coef']
    with np.load(old/'locked.npz') as z:
        locked={a:z['ridge_main_'+a][:,:,3:5] for a in ['BL','BLH']}
    dest=local/'fits'
    dest.mkdir()
    pred={key:np.full((len(m),50,len(labels)),np.nan) for key,labels in (normal|oracle).items()}
    theta=np.full((len(m),50),np.nan)
    errors=[]
    with mp.get_context('fork').Pool(cfg['workers']) as pool:
        for k,j,t,out,gap in pool.imap_unordered(one,[(f,k) for f in range(3) for k in range(50)]):
            assert np.isnan(theta[j,k]).all()
            theta[j,k]=t
            errors.append(gap)
            for key,value in out.items():
                pred[key][j,k]=value
            if len(errors)%50==0:
                print(len(errors),'fold-steps',flush=True)
    assert len(errors)==150 and all(np.isfinite(v).all() for v in [theta,*pred.values()])
    for name,keys in [('normal',normal),('oracle',oracle)]:
        np.savez(dest/(name+'.npz'),**{key:pred[key] for key in keys})
    np.save(dest/'theta.npy',theta)
    (dest/'complete.json').write_text(json.dumps(dict(replay=max(errors))))
    print('locked',max(errors))
