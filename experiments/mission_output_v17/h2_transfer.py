"""Can the part of p error explained by the attitude Oracle itself be forecast?"""
from h2_probe import HERE, V16, AB_PHASE, data, prefix_features, project_history
import numpy as np
import pandas as pd
from scipy.linalg import solve


def linear_fit(x, y, penalty=.05):
    mu=x.mean(0)
    sd=x.std(0).clip(1e-5)
    z=(x-mu)/sd
    bias=y.mean(0)
    w=solve(z.T@z+penalty*len(x)*np.eye(z.shape[1]),z.T@(y-bias),assume_a='pos')/sd[:,None]
    return w,bias-mu@w


def main():
    b, roster = data('train')
    flat=b['y'][:,:26].reshape(len(roster),-1)
    records=[]
    for fold in range(3):
        with np.load(V16/'predictions'/f'{AB_PHASE}_fold{fold}.npz') as archive:
            ids,pred,ctx=archive['rows'],archive['pred'],archive['ctx']
        frame=roster.iloc[ids].reset_index(drop=True)
        y=b['y'][ids,26:]
        control=b['u'][ids,26:]
        hist={}
        h=np.load(HERE/'.h2cache'/f'hidden{fold}.npy',mmap_mode='r')
        forecasts=np.zeros((len(ids),40,5),'f4')
        coefs={}
        for date in frame.date.unique():
            hist[date],mu,scale,vec=project_history(flat[ids],frame.date.to_numpy()!=date)
            coefs[f'{date}_pca_mu']=mu
            coefs[f'{date}_pca_scale']=scale
            coefs[f'{date}_pca_basis']=vec
        for k in range(10,50):
            def flatten(v):
                return prefix_features(v,k).reshape(len(ids),-1)
            observed=flatten(y[:,:,:2]-pred[:,:,:2]).astype('f8')
            shared=np.column_stack([ctx,h[:,k],flatten(control),flatten(pred[:,:,[5]])])
            true=(y[:,k,5]-pred[:,k,5]).astype('f8')
            for date,test in frame.groupby('date').indices.items():
                train=frame.date.to_numpy()!=date
                x=np.column_stack([hist[date],shared]).astype('f8')
                teacher,bt=linear_fit(observed[train],true[train,None])
                projected=observed@teacher+bt
                roll_change=(y[:,k,0]-y[:,k-1,0]).astype('f8')[:,None]
                slope,offset=linear_fit(roll_change[train],true[train,None])
                roll_projected=roll_change@slope+offset
                targets=np.column_stack([true,projected,roll_projected])
                w,bias=linear_fit(x[train],targets[train])
                fits=np.column_stack([x[test]@w+bias,projected[test],roll_projected[test]])
                forecasts[test,k-10]=fits
                coefs[f'{k}_{date}_student']=np.vstack([bias,w])
                coefs[f'{k}_{date}_teacher']=np.vstack([bt,teacher])
                coefs[f'{k}_{date}_roll']=np.vstack([offset,slope])
                for flight,ii in frame.iloc[test].groupby('flight').indices.items():
                    target=true[test[ii]]
                    for col,name in enumerate(('direct','distilled','roll_distilled','attitude_oracle','roll_oracle')):
                        e=target-fits[ii,col]
                        records.append((fold,date,flight,17,20*(k+1),name,len(ii),target@target,e@e))
        np.savez_compressed(HERE/'predictions'/f'h2_transfer_{fold}.npz',rows=ids,corrections=forecasts)
        np.savez_compressed(HERE/'weights'/f'h2_transfer_{fold}.npz',**coefs)
    tab=pd.DataFrame(records,columns='fold date flight seed ms method n raw_sse sse'.split())
    tab.to_parquet(HERE/'results/h2_transfer.parquet',index=False)
    grouped=tab.groupby(['method',tab.ms>500])[['raw_sse','sse']].sum()
    print(1-grouped.sse/grouped.raw_sse)


if __name__=='__main__':
    main()
