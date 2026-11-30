"""Strict held-date tests of causal residual corrections on fold-local V1."""
from diagnostics import HERE, OUT, array, roster, oracle, rms
from train_history import HistoryModel
import numpy as np
import pandas as pd
import torch

def fold_model(fold):
    ck=torch.load(HERE/'weights'/f'full_17_fold{fold}.pt',map_location='cpu',weights_only=False)
    model=HistoryModel('full').eval()
    model.load_state_dict(ck['network'])
    return model,ck['stats']

def predictions(model,h,u,stats,ids):
    with torch.no_grad():
        outputs=[]
        for batch in np.array_split(ids,(len(ids)+127)//128):
            tape=np.pad(u[batch,26:],((0,0),(0,0),(0,4)))
            z=model(torch.from_numpy(h[batch]),torch.from_numpy(tape))
            outputs.append(z.numpy()*stats['ys']+stats['ym'])
    return np.concatenate(outputs).astype('f4')

def solve(x,t):
    mu=x.mean(0);sd=x.std(0).clip(.0001)
    x=(x-mu)/sd
    ym=t.mean(0)
    b=np.linalg.solve(x.T@x+.001*len(x)*np.eye(x.shape[1]),x.T@(t-ym))
    return lambda a: ((a-mu)/sd)@b+ym

def main():
    torch.set_num_threads(3)
    r=roster('train')
    y=array('train_y')
    controls=array('train_u')
    kgrid=np.arange(5,45)
    results=[]
    for fold in range(3):
        model,st=fold_model(fold)
        u=((controls-st['um'])/st['us']).astype('f4')
        h=np.concatenate([(y[:,:26]-st['ym'])/st['ys'],array('train_head'),u[:,:26]],-1).astype('f4')
        learn=np.flatnonzero(r.fold!=fold); held=np.flatnonzero(r.fold==fold)
        pred=np.empty_like(y[:,26:])
        pred[learn]=predictions(model,h,u,st,learn)
        pred[held]=np.load(HERE/'predictions'/f'full_17_fold{fold}.npy')
        _,labels=oracle(pred[:,:,5],y[:,26:,5])
        history=h[:,[0,10,20,24,25]].reshape(len(h),-1)
        prefix=u[:,26:].cumsum(1)/np.arange(1,51)[None,:,None]
        # Predict window-level oracle labels from features available at each lead.
        # Calibration uses the same fold-local base on its fitting dates.
        for k in kgrid:
            features=np.column_stack([history,u[:,26+k],prefix[:,k]])
            pars=solve(features[learn],np.column_stack(list(labels.values()))[learn])(features[held])
            x=pred[held,:,5]
            # Causal centering and time extrapolation use only the forecast prefix.
            center=x[:,:k+1].mean(1)
            def shifted(offset):
                lag=np.rint(offset).astype(int).clip(-5,5)
                # For leads beyond the available forecast prefix, continue its
                # last 3-step mean slope instead of reading later controls.
                backward=x[np.arange(len(x)),k+np.minimum(lag,0)]
                return backward+np.maximum(lag,0)*(x[:,k]-x[:,k-3])/3
            lag=shifted(pars[:,2])
            actual=y[held,26+k,5]
            gain=pars[:,1].clip(0,None)
            vals=dict(raw=x[:,k],bias=x[:,k]+pars[:,0],gain=center+gain*(x[:,k]-center),shift=lag,joint=center+pars[:,3].clip(0,None)*(shifted(pars[:,4])-center))
            for day,ii in r.iloc[held].groupby('date').indices.items():
                for key,val in vals.items():
                    results.append(dict(fold=fold,date=day,k=k+1,axis='p',model=key,mse=np.mean((val[ii]-actual[ii])**2)))
        # History-conditioned time basis: fit nested linear and quadratic
        # residual heads to the same base on its fitting dates, score held dates.
        # Orthogonal lead bases make least squares separable across time.
        T=np.linspace(-1,1,50)
        Q=np.linalg.qr(np.array([np.ones(50),T,T*T]).T)[0]
        residual=y[:,26:,2:4]-pred[:,:,2:4]
        coeff=np.einsum('ntv,tk->nkv',residual[learn],Q).reshape(len(learn),-1)
        b=solve(history[learn],coeff)(history[held]).reshape(-1,3,2)
        for size in (0,2,3):
            rem=residual[held]-np.einsum('nkv,tk->ntv',b[:,:size],Q[:,:size])
            for day,ii in r.iloc[held].groupby('date').indices.items():
                results.append(dict(fold=fold,date=day,k=0,axis='horizontal',model=f'basis{size}',mse=(rem[ii]**2).mean()))
    df=pd.DataFrame(results)
    df.to_csv(OUT/'crossfit.csv.gz',index=False)
    print(np.sqrt(df.groupby(['axis','model']).mse.mean()))
if __name__=='__main__': main()
