from neighbors import *
from hold_model import HeldCommandMemory
def main():
    fit.gpu();tr,r=data('train');dev,g=data('dev')
    rows=[];errors=[]
    for f in range(3):
        z=np.load(PRED/f'{AB_PHASE}_fold{f}.npz')
        ids=z['rows']
        j=disjoint(r.iloc[ids].reset_index(drop=True))
        rows.extend(ids[j]);errors.append(tr['y'][ids[j],26:,5]-z['hold'][j,:,5])
    train=np.asarray(rows);res=np.concatenate(errors)
    y=tr['y'][train,26:,5]
    ids=np.flatnonzero(g.scope=='new_mission')
    state=HeldCommandMemory.fit(tr['y'][train,:26],tr['u'][train,:26],tr['u'][train,26],tr['phase'][train,25],res,train)
    np.savez_compressed(HERE/'weights/hold_library.npz',**state)
    memory=HeldCommandMemory(state)
    inputs=(dev['y'][ids,:26],dev['u'][ids,:26],dev['u'][ids,26],dev['phase'][ids,25])
    idx=memory.retrieve(*inputs)
    motion_idx=memory.retrieve(*inputs,channels=1)
    shuffled=res.copy()
    rng=np.random.default_rng(17)
    for ii in r.iloc[train].groupby('date').indices.values():
        shuffled[ii]=res[rng.permutation(ii)]
    np.savez_compressed(PRED/'hold_retrieval.npz',rows=ids,donors=train[idx],correction=res[idx].mean(1))
    records=[]
    for seed in SEEDS:
        pr,_=forward(original(AB_PHASE,seed),{k:v[ids] for k,v in dev.items()},True)
        np.save(PRED/f'hold_base_{seed}.npy',pr)
        truth=dev['y'][ids,26:,5]
        for method,late in [('V2',pr[:,:,5]),('global',pr[:,:,5]+res.mean(0)),('local',pr[:,:,5]+res[idx].mean(1)),('motion',pr[:,:,5]+res[motion_idx].mean(1)),('shuffled',pr[:,:,5]+shuffled[idx].mean(1)),('mean',y[idx].mean(1))]:
            pred=pr[:,:,5].copy();pred[:,10:]=late[:,10:]
            for (day,flight),ii in g.iloc[ids].groupby(['date','flight']).indices.items():
                for lo,hi in [(0,50),(10,25),(25,50),(49,50)]:
                    records.append((method,day,flight,seed,lo+1,hi,len(ii),np.mean((truth[ii,lo:hi]-pred[ii,lo:hi])**2)**.5))
    pd.DataFrame(records,columns='model date flight seed first last n p'.split()).to_csv(OUT/'hold_transfer.csv.gz',index=False)
if __name__=='__main__':main()
