from v16 import *
from scipy.linalg import solve
def ridge(x,y):
    mu=x.mean(0);sd=x.std(0).clip(1e-5);z=(x-mu)/sd
    offset=y.mean(0);c=z.T@z+.05*len(z)*np.eye(z.shape[1])
    w=solve(c,z.T@(y-offset),assume_a='pos')
    return lambda a:(a-mu)/sd@w+offset
def main():
    fit.gpu(); b,r=data('dev'); ids=np.flatnonzero(r.scope=='new_mission')
    tr,rr=data('train')
    x=tr['y'][:,:26,5:];future=tr['y'][:,26:36,5:]
    linear=ridge(x.reshape(len(x),-1),future.reshape(len(x),-1))
    h=b['y'][ids,:26,5:];y=b['y'][ids,26:]
    t=np.arange(-4,1);slope=np.einsum('btc,t->bc',h[:,-5:],t-t.mean())/np.sum((t-t.mean())**2)
    static=dict(hold=np.repeat(h[:,-1:],10,axis=1),trend=h[:,-1:]+np.arange(1,11)[None,:,None]*slope[:,None],ridge=linear(h.reshape(len(h),-1)).reshape(-1,10,3))
    overall=[];bands=[]; ranks=[];components=[]; sim=[];dist=[]
    for seed in SEEDS:
        model=original(AB_PHASE,seed)
        H,T=model.encode_inputs(*fit.input_args(b))
        H=H[ids];T=T[ids]
        with torch.no_grad():
            base=torch.cat([model.net.baseline(x,u) for x,u in zip(H.split(256),T.split(256))])
        w=model.net.weight.detach().cpu().numpy()
        hist=H[:,:,:8].cpu().numpy().reshape(len(H),-1)
        basis=base[:,:10].cpu().numpy()
        flat=w.reshape(10,-1)
        unit=flat/np.linalg.norm(flat,axis=1,keepdims=True)
        for i,j in np.ndindex(10,10):sim.append((seed,i+1,j+1,(unit@unit.T)[i,j]))
        for name,matrix in [('time',flat),('all_outputs',w.reshape(30,-1)),*[(str(i+1),row) for i,row in enumerate(w)]]:
            s=np.linalg.svd(matrix,compute_uv=False);p=s**2/(s@s)
            ranks.append((seed,name,len(s),np.exp(-(p*np.log(p)).sum()),int(np.searchsorted(np.cumsum(p),.95))+1,','.join(map(str,s))))
        for k in range(10):
            z=np.column_stack([hist,basis[:,k]])
            for a in range(3):
                contrib=(z*w[k,a])*float(model.ys[5+a])
                total=contrib.sum(1)
                covariance=((contrib-contrib.mean(0))*(total-total.mean())[:,None]).mean(0)
                for j in range(216):components.append((seed,k+1,'pqr'[a],j//8-25 if j<208 else 0,'hist' if j<208 else 'base',AXES[j%8],w[k,a,j],np.sqrt((contrib[:,j]**2).mean()),covariance[j]))
        fr=np.load(PRED/f'frozen_{seed}.npy')
        entries=dict(static) if seed==17 else {}
        for name,pred in [(COMBINED,archived(COMBINED,seed)),(AB_PHASE,archived(AB_PHASE,seed)),('frozen',fr)]:
            entries[name]=pred[ids,:10,5:]
            overall.extend(score(pred[ids],'dev',r.iloc[ids],name,seed))
        for name,pred in entries.items():
            for (day,flight),ii in r.iloc[ids].groupby(['date','flight']).indices.items():
                mse=((pred[ii]-y[ii,:10,5:])**2).mean(0)
                for k,a in np.ndindex(10,3):bands.append((name,seed,day,flight,k+1,'pqr'[a],len(ii),np.sqrt(mse[k,a])))
    for fold in range(3):
        ix=np.flatnonzero(rr.fold==fold)
        for name in (COMBINED,AB_PHASE):
            with np.load(PRED/f'{name}_fold{fold}.npz') as z:oof=z['pred']
            ins=np.load(PRED/f'in_sample_{name}.npy',mmap_mode='r')[ix]
            for tag,pr in [('fit',ins),('OOF',oof)]:
                e=tr['y'][ix,26:,5:]-pr[:,:,5:]
                for day,ii in rr.iloc[ix].groupby('date').indices.items():
                    for a,axis in enumerate('pqr'):
                        v=e[ii,:10,a]
                        dist.append((name,fold,day,tag,axis,v.mean(),v.std(),np.quantile(abs(v),.95)))
    pd.DataFrame(overall).to_csv(OUT/'freeze_flight.csv.gz',index=False)
    pd.DataFrame(bands,columns='model seed date flight lead axis n rmse'.split()).to_csv(OUT/'simple.csv.gz',index=False)
    for rows,name,cols in [(ranks,'rank','seed matrix n effective rank95 singular'),(sim,'similarity','seed lead1 lead2 cosine'),(components,'components','seed lead axis offset source channel weight rms covariance'),(dist,'residual_transfer','model fold date origin axis mean std abs95')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(OUT/(name+'.csv.gz'),index=False)
if __name__=='__main__':main()
