"""Same-base leave-one-date-out ridge on each four-date OOF partition."""
from signals import HERE, EXEC, AERO, np, pd, roster
from metrics import array, AXES

V13=HERE.parent/'mission_history_v13'
ANCHORS=[0,10,20,25]

def normalize(x,learn):
    valid=np.isfinite(x)
    n=valid[learn].sum(0).clip(1)
    mu=np.where(valid[learn],x[learn],0).sum(0,dtype='f8')/n
    sd=np.sqrt(np.where(valid[learn],(x[learn]-mu)**2,0).sum(0)/n)
    return np.where(valid,(x-mu)/np.maximum(sd,1e-4),0).astype('f4')

def extras(split):
    with np.load(HERE/'cache'/f'{split}.npz') as f:
        groups=[]
        for keys in [EXEC,AERO]:
            x=np.concatenate([f[k] for k in keys],-1)
            groups.append(np.concatenate([x,np.isfinite(x).astype('f4')],-1))
        return groups

def screen():
    frame=roster('train')
    obs=array('train_y')
    controls=array('train_u')
    hist=np.concatenate([obs[:,:26],array('train_head'),controls[:,:26]],-1)[:,ANCHORS].reshape(len(frame),-1)
    act,aero=[x[:,ANCHORS].reshape(len(frame),-1) for x in extras('train')]
    rows=[]
    for fold in range(3):
        held=np.flatnonzero(frame.fold==fold)
        pred=np.load(V13/'predictions'/f'full_17_fold{fold}.npy')
        res=obs[held,26:]-pred
        g=frame.iloc[held]
        for day in g.date.unique():
            fit=(g.date!=day).to_numpy()
            ev=~fit
            assert g[fit].date.nunique()==3
            for step in (9,24,49):
                base=np.column_stack([hist[held],controls[held,26+step],controls[held,26:27+step].mean(1),pred[:,step],pred[:,:step+1].mean(1)])
                target=res[:,step].astype('f8')
                for name,features in [('R0',None),('Rbase',[base]),('Ract',[base,act[held]]),('Raero',[base,aero[held]]),('Rboth',[base,act[held],aero[held]])]:
                    err=target[ev]
                    if features:
                        x=normalize(np.column_stack(features),fit).astype('f8')
                        mu=target[fit].mean(0)
                        b=np.linalg.solve(x[fit].T@x[fit]+.001*fit.sum()*np.eye(x.shape[1]),x[fit].T@(target[fit]-mu))
                        err=err-x[ev]@b-mu
                    for task in ['ALL',*g[ev].task.unique()]:
                        mask=np.ones(ev.sum(),bool) if task=='ALL' else (g[ev].task==task).to_numpy()
                        mse=(err[mask]**2).mean(0)
                        var=target[ev][mask].var(0)
                        rows.append(dict(fold=fold,date=day,task=task,lead=step+1,model=name,n=mask.sum(),**dict(zip(AXES,np.sqrt(mse))),
                                         v_vec=np.sqrt(mse[2:5].sum()),w_vec=np.sqrt(mse[5:].sum()),
                                         **dict(zip(['r2_'+a for a in AXES],1-mse/np.maximum(var,1e-14)))))
    out=pd.DataFrame(rows)
    out.to_csv(HERE/'results/screen.csv.gz',index=False)
    print(out.query("task=='ALL'").groupby(['model','lead'])[['v_vec','w_vec','p','vD']].mean())
if __name__=='__main__':screen()
