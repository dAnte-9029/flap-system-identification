from neighbors import *
def main():
    b,r=data('train')
    files={i:np.load(PRED/f'{AB_PHASE}_fold{i}.npz') for i in range(3)}
    parts=[]
    for i,z in files.items():
        rr=r.iloc[z['rows']].reset_index().rename(columns={'index':'archive_row'})
        eligible=[]
        for _,g in rr.groupby(['flight','segment','key']):
            g=g.sort_values('idx')
            for run in np.split(g.index.to_numpy(),np.flatnonzero(np.diff(g.idx)!=10)+1):
                eligible.extend(run[4:])
        j=disjoint(rr.loc[sorted(eligible)])
        parts.append((rr.iloc[j],{k:z[k][j,:,5:] for k in ('pred','hold')}))
    f=pd.concat([p[0] for p in parts],ignore_index=True)
    ids=f.archive_row.to_numpy()
    base={k:np.concatenate([p[1][k] for p in parts]) for k in ('pred','hold')}
    y=b['y'][ids,26:,5:];h=b['y'][ids,:26];u=b['u'][ids]
    origin=b['phase'][ids,25]
    ph=np.column_stack([np.cos(origin[:,0]),np.sin(origin[:,0]),origin[:,1]])
    rows=[]
    for day in f.date.unique():
        test=np.flatnonzero(f.date==day)
        for pooled in (False,True):
            train=np.flatnonzero((f.date!=day)&(pooled|(f.fold==f.fold[test[0]])))
            anchor=train[np.linspace(0,len(train)-1,96,dtype=int)]
            query=np.r_[anchor,test]
            invalid=f.date.to_numpy()[anchor,None]==f.date.to_numpy()[train]
            fixed=sum(distances(x,train,query) for x in (h,u[:,:26],ph))
            for mode in ('pred','hold'):
                prefix=0
                for k in range(50):
                    ctl=u[:,26+k] if mode=='pred' else u[:,26]
                    prefix+=distances(ctl,train,query)
                    if k<10:continue
                    dist=(fixed+prefix/(k+1))/4
                    dist[:len(anchor)][invalid]=np.inf
                    nn=np.argpartition(dist,31,axis=1)[:,:32]
                    nn=np.take_along_axis(nn,np.argsort(np.take_along_axis(dist,nn,1),axis=1),1)
                    state=np.column_stack([h[:,-1],h[:,-1,5:]-h[:,-5,5:],ph,ctl])
                    state=(state-state[train].mean(0))/state[train].std(0).clip(1e-4)
                    for count in (16,32):
                        delta=np.take_along_axis(dist,nn[:,count-1:count],1).ravel()
                        donors=train[nn[len(anchor):,:count]]
                        x=state[donors];xm=x.mean(1);dx=x-xm[:,None]
                        gram=dx.transpose(0,2,1)@dx+count*.25*np.eye(x.shape[2])
                        weights=np.linalg.solve(gram,(state[test]-xm)[...,None])
                        weights=(dx@weights)[:,:,0]+1/count
                        vals=y[donors,k]
                        control=base[mode][test,k]
                        estimates={'mean':vals.mean(1),'linear':(weights[:,:,None]*vals).sum(1)}
                        if not pooled:
                            estimates['innovation']=control+(vals-base[mode][donors,k]).mean(1)
                        for method,value in estimates.items():
                            err=np.square(value-y[test,k]);raw=np.square(control-y[test,k])
                            for th,mask in [('all',np.ones(len(test),bool)),('tight',delta[len(anchor):]<=np.median(delta[:len(anchor)]))]:
                                for flight,ii in f.iloc[test].groupby('flight').indices.items():
                                    j=ii[mask[ii]]
                                    if not len(j):continue
                                    for a,axis in enumerate('pqr'):
                                        rows.append((day,flight,mode,pooled,k+1,count,method,th,axis,len(j),raw[j,a].sum(),err[j,a].sum()))
    pd.DataFrame(rows,columns='date flight control pooled lead k method support axis n raw_sse sse'.split()).to_parquet(OUT/'local_check.parquet',index=False)
if __name__=='__main__':main()
