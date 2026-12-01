"""Causal-prefix residual probes on the frozen out-of-fold V2 predictions."""
from extract import HERE, EXP, roster
import sys
import numpy as np
import pandas as pd
from scipy.linalg import solve

sys.path.insert(0, str(EXP / 'mission_output'))
from metrics import AXES, array

MODEL = 'HistorySkipDenseHeadPhase'
ARMS = ['V2','E1-0','E1-1','E1-2','E1-3','E1-4','E1-5']
GROUP = {'E1-2': np.arange(4), 'E1-3':np.arange(4,10), 'E1-4':np.arange(10,13), 'E1-5':np.arange(13)}
TAPS = [0, 10, 20, 25]


def inputs(split, seed=17):
    rows = np.load(HERE / '.cache' / (split + '_rows.npy'))
    exe = np.load(HERE / '.cache' / (split + '.npy'), mmap_mode='r')
    r = roster(split).iloc[rows].copy()
    valid = np.isfinite(exe).all((1,2))
    r = r[valid]
    rows = r.index.to_numpy()
    exe = np.asarray(exe[valid])
    y, u, head = [array(split+'_'+key)[rows] for key in ('y','u','head')]
    pred = np.empty_like(y[:,26:])
    if split == 'train':
        for fold in range(3):
            z=np.load(EXP / 'mission_angular_v16/predictions' / f'{MODEL}_fold{fold}.npz')
            loc = pd.Index(z['rows']).get_indexer(rows[r.fold==fold])
            assert (loc>=0).all()
            pred[r.fold==fold] = z['pred'][loc]
    else:
        pred[:] = np.load(EXP / 'mission_output_v15/predictions' / f'{MODEL}_{seed}.npy', mmap_mode='r')[rows]
    hist = np.concatenate((y[:,:26], head, u[:,:26]), -1)[:,TAPS].reshape(len(r), -1)
    past = exe[:,TAPS].reshape(len(r), -1)
    lateral = np.stack([(exe[:,:,0]-exe[:,:,1])/2,exe[:,:,2]],-1)
    activity = np.sqrt(np.square(np.diff(lateral[:,25:],axis=1)).mean((1,2)))
    return r, hist, past, u[:,26:], pred, exe[:,26:], y[:,26:]-pred, activity


def prefix(seq, k):
    return np.concatenate((seq[:,k],seq[:,:k+1].mean(1),seq[:,k]-seq[:,max(0,k-3)]),axis=1)


def design(hist, past, u, pred, exe, k):
    base = np.column_stack((hist,prefix(u,k),prefix(pred,k)))
    pexec = prefix(exe,k).reshape(len(hist),3,13)
    return np.column_stack((base, past, pexec.reshape(len(hist),-1))), base.shape[1], past.shape[1]


def score(result, errors, g, q75, activity, role, seed):
    groups = {'all': np.ones(len(g),bool), 'ordinary':activity<=q75,'lateral_active':activity>q75}
    for condition, active in groups.items():
        subset = g[active]
        err = errors[active]
        for (date,flight), ii in subset.groupby(['date','flight']).indices.items():
            for horizon, sl in [('near',slice(0,10)),('mid',slice(10,25)),('late',slice(25,50)),('all',slice(0,50)),('1s',slice(49,50))]:
                mse = np.square(err[ii,sl]).mean((0,1),dtype='f8')
                result.append(dict(role=role,seed=seed,condition=condition,date=date,flight=flight,horizon=horizon,
                              n=len(ii),**dict(zip(AXES,np.sqrt(mse))),v_vec=np.sqrt(mse[2:5].sum()),w_vec=np.sqrt(mse[5:].sum())))


def screen():
    r, hist, past, u, pred, exe, residual, activity = inputs('train')
    output=[]
    for fold, inds in r.groupby('fold').indices.items():
        frame=r.iloc[inds]
        errors={arm:np.empty_like(residual[inds]) for arm in ARMS}
        errors['V2'][:]=residual[inds]
        weights={}
        for k in range(50):
            x,b,h=design(hist[inds],past[inds],u[inds],pred[inds],exe[inds],k)
            common=np.arange(b+h)
            designs={'E1-0':np.arange(b),'E1-1':common}
            for arm, cols in GROUP.items():
                designs[arm]=np.r_[common, (np.arange(3)[:,None]*13+cols+b+h).ravel()]
            for day, ev in frame.groupby('date').indices.items():
                fit=(frame.date!=day).to_numpy()
                assert frame[fit].date.nunique()==3
                mu=x[fit].mean(0,dtype='f8')
                sd=x[fit].std(0,dtype='f8').clip(.0001)
                z=(x-mu)/sd
                target=residual[inds,k]
                intercept=target[fit].mean(0,dtype='f8')
                train=z[fit]
                cross=train.T@(target[fit]-intercept)
                gram=train.T@train+(.01*fit.sum())*np.eye(x.shape[1])
                for arm,cols in designs.items():
                    w=solve(gram[np.ix_(cols,cols)],cross[cols],assume_a='pos')
                    errors[arm][ev,k]=target[ev]-(z[ev][:,cols]@w+intercept)
                    weights[f'{day}_{k}_{arm}']=np.row_stack([w/sd[cols,None],intercept-(mu[cols]/sd[cols])@w]).astype('f4')
        np.savez_compressed(HERE / f'probe_weights_{fold}.npz',**weights)
        for arm in ARMS:
            records=[]
            for day,ev in frame.groupby('date').indices.items():
                threshold=np.quantile(activity[inds][frame.date!=day],.75)
                score(records,errors[arm][ev],frame.iloc[ev],threshold,activity[inds][ev],'OOF',17)
            output.extend([dict(arm=arm,**rec) for rec in records])
        print('completed fold',fold,flush=True)
    summarize(pd.DataFrame(output),'oof')


def summarize(frame, stem):
    cfg = pd.read_csv(EXP/'mission_execution_v14/results/configs.csv.gz')[['log','firmware']].drop_duplicates()
    frame=frame.merge(cfg,left_on='flight',right_on='log',validate='many_to_one')
    frame.to_csv(HERE / f'{stem}_flight.csv.gz',index=False)
    keys=['arm','role','condition','horizon']
    metrics=AXES+['v_vec','w_vec']
    dates=frame.groupby(keys+['date','seed'])[metrics].mean()
    dates.to_csv(HERE / f'{stem}_date.csv.gz')
    dates.groupby(keys)[metrics].mean().to_csv(HERE / f'{stem}_summary.csv')
    frame.groupby(keys+['firmware','date','seed'])[metrics].mean().groupby(keys+['firmware']).mean().to_csv(HERE/f'{stem}_firmware.csv.gz')

if __name__ == '__main__':
    screen()
