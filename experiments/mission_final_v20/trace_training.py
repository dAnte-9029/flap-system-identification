"""Reconstruct missing development curves for seed 17; accept only endpoint parity."""
from evaluation import *
from fit_final import trainer
from benchmark import load
def trace(arm):
    seed=17
    b,r=v16.data('train')
    model,_,_=trainer.frozen(seed)
    if arm=='M5':model.mask4.fill_(1)
    h,t=trainer.encoded(model,b)
    target=(v16.fit.tensor(b['y'][:,26:])-model.ym)/model.ys
    w=v16.fit.tensor(np.asarray(v16.ck(v16.AB_PHASE,seed)['stats']['weights'],dtype='f4'))
    db,dr=v16.data('dev')
    ids=np.flatnonzero(dr.scope=='new_mission')
    dr=dr.iloc[ids]
    db=trainer.take(db,ids)
    net=build_arm(arm,seed).cuda().train()
    model.net=net
    plans,_=v16.fit.sampling_plan(r,seed,8000,False)
    lr=torch.tensor(v16.fit.schedule(1),device='cuda')
    opt=torch.optim.Adam(net.parameters(),lr=lr,capturable=True,fused=True)
    records=[]
    for bs,(indices,_,_,first) in plans.items():
        ix=torch.zeros(bs,device='cuda',dtype=torch.long)
        def update():
            opt.zero_grad(set_to_none=False)
            loss=((net(h[ix],t[ix])-target[ix]).square()*w).mean()
            (loss+loss.new_zeros(())).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        for j,index in enumerate(indices):
            k=first+j
            lr.fill_(v16.fit.schedule(k))
            ix.copy_(index)
            if j==0:update()
            elif j==1:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):update()
                graph.replay()
            else:graph.replay()
            if k in (3200,4800,6400,7200,8000):
                model.eval()
                pred=trainer.predict(model,db)
                error=(pred-db['y'][:,26:])**2
                for (date,flight),ii in dr.groupby(['date','flight']).indices.items():
                    e=error[ii].mean((0,1))
                    records.append((arm,seed,k,date,flight,np.sqrt(e[2:5].sum()),np.sqrt(e[5:].sum())))
                net.train()
        del graph
    path=OUT/'predictions'/f'{arm}_17.npy'
    # Physical output replay, allowing CPU/GPU roundoff in the archived Full.
    np.testing.assert_allclose(pred,np.load(path),atol=5e-5,rtol=1e-5)
    print(arm,flush=True)
    return records
if __name__=='__main__':
    v16.fit.gpu()
    runs=[]
    for arm in ('Full','wide','MLP','GRU','LSTM','M5','mlp'):
        runs+=trace(arm)
        pd.DataFrame(runs,columns='arm seed step date flight speed rate'.split()).to_parquet(OUT/'replayed_development.parquet',index=False)
