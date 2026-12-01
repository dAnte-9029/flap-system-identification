"""Leave-one-date-out probes *within* the four unseen dates of a fixed V2."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
V16 = HERE.parent / "mission_angular_v16"
sys.path.insert(0, str(V16))
from v16 import AB_PHASE, data

AUX = [0, 1, 6, 7, 2, 3, 4]  # exclude p from every auxiliary block
DIM = 12.0                    # effective ridge degrees of freedom; intercept is separate


def project_history(x, fit):
    """Projection fitted only on the three dates supplying residual labels."""
    mu = x[fit].mean(0)
    scale = np.maximum(x[fit].std(0), 1e-5)
    z = (x-mu)/scale
    _, vec = eigh(z[fit].T @ z[fit], subset_by_index=(z.shape[1]-20,z.shape[1]-1))
    return z @ vec, mu, scale, vec


def prefix_features(x, k):
    """Current, latest change, trailing trend, vibration and full-prefix mean."""
    current = x[:, k]
    short = x[:, max(0,k-4):k+1]
    diff = current - x[:, max(0,k-1)]
    trend = current - short[:,0]
    roughness = np.abs(np.diff(short,axis=1)).mean(1) if k else np.zeros_like(current)
    return np.stack([current,diff,trend,roughness,x[:,:k+1].mean(1)],axis=1)


def ridge(moments, columns, n, target_df):
    # Columns of the moment matrix end with the target and constant.
    x = moments[np.ix_(columns,columns)]
    mu = moments[columns,-1]/n
    cross = moments[columns,-2]/n - mu*moments[-2,-1]/n
    cov = x/n - mu[:,None]*mu
    sd = np.sqrt(np.maximum(np.diag(cov),1e-10))
    cov = cov/sd[:,None]/sd
    eig, v = eigh(cov, check_finite=False)
    eig = eig.clip(0)
    # Match trace of the hat matrix. The common predictors span >= 12 directions.
    low, high = 1e-6, max(1., eig.sum())
    for _ in range(26):
        mid = (low+high)*.5
        if (eig/(eig+mid)).sum()>target_df:
            low = mid
        else:
            high = mid
    weight = (v @ ((v.T @ (cross/sd))/(eig+high)))/sd
    bias = moments[-2,-1]/n - mu@weight
    return weight, bias


def design(hist,ctx,hidden,control,pred,y,k):
    fields = []
    columns = {}
    width = 0
    def add(name, val):
        nonlocal width
        a = np.ascontiguousarray(val.reshape(len(val),-1),dtype='f4')
        columns[name] = np.arange(width,width+a.shape[1])
        fields.append(a)
        width += a.shape[1]
    add('history',hist)
    add('p',prefix_features(pred[:,:,[5]],k))
    add('control',prefix_features(control,k))
    add('ctx',ctx)
    add('hidden',hidden[:,k])
    tensor = {}
    for key,values in [('pred',pred),('truth',y),('error',y-pred)]:
        arr = prefix_features(values[:,:,AUX],k)
        tensor[key] = arr
        for group,ids in [('att',[0,1]),('rate',[2,3]),('vel',[4,5,6])]:
            add(key+group+'now',arr[:,0,ids])
            add(key+group+'past',arr[:,1:,ids])
    # Identical nonlinear feature maps of three representations for a flexible probe.
    for key in ('pred','truth','error'):
        arr = tensor[key]
        add(key+'nonlinear',np.concatenate([arr[:,0]*np.abs(arr[:,0]),arr[:,0]*pred[:,k,5,None],
                                           arr[:,0]*arr[:,2]],1))
    base = ['history','p']
    controlled = base+['control','ctx']
    strong = controlled+['hidden']
    arms={'O0':base,'Uctx':controlled,'hidden':strong}
    for key,tag in [('pred','O4'),('truth','O5'),('error','O6')]:
        groups = ['att','rate','vel']
        now = [key+g+'now' for g in groups]
        past = [key+g+'past' for g in groups]
        arms[tag+'_now']=base+now
        arms[tag+'_prefix']=base+now+past
        arms[tag+'_nonlinear']=base+now+past+[key+'nonlinear']
        arms[tag+'_strong']=strong+now+past
        for i,g in enumerate(groups,1):
            code = 'O'+str(i) if key=='pred' else tag+'_'+g
            arms[code+'_now']=base+[key+g+'now']
            arms[code+'_prefix']=base+[key+g+'now',key+g+'past']
    indices = {key:np.concatenate([columns[name] for name in values]) for key,values in arms.items()}
    residual = y[:,k,5]-pred[:,k,5]
    add('target',residual)
    add('constant',np.ones(len(y)))
    return np.column_stack(fields),indices


def main():
    batch,roster=data('train')
    flat=batch['y'][:,:26].reshape(len(roster),-1)
    records=[]
    for fold in range(3):
        archive=np.load(V16/'predictions'/f'{AB_PHASE}_fold{fold}.npz')
        rows=archive['rows']
        frame=roster.iloc[rows].reset_index(drop=True)
        pred=archive['pred']
        y=batch['y'][rows,26:]
        control=batch['u'][rows,26:]
        hidden=np.load(HERE/'.h2cache'/f'hidden{fold}.npy',mmap_mode='r')
        ctx=archive['ctx']
        ids=frame.groupby('date').indices
        flights=frame.groupby(['date','flight']).indices
        all_weights={}
        selected={}
        projections={}
        for day in ids:
            projections[day],mu,scale,vec=project_history(flat[rows],frame.date!=day)
            all_weights[f'{day}_pca_mu']=mu
            all_weights[f'{day}_pca_scale']=scale
            all_weights[f'{day}_pca_basis']=vec
        xp=next(iter(projections.values()))
        for k in range(50):
            x,designs=design(xp,ctx,hidden,control,pred,y,k)
            target=x[:,-2].astype('f8')
            # Each date uses its own donor-only PCA. All remaining transforms use
            # current/past values and are independent of the query distribution.
            forecast={'V2':np.zeros(len(rows),'f4')}
            forecast.update({arm:np.empty(len(rows),'f4') for arm in designs})
            for date,ii in ids.items():
                x[:,:xp.shape[1]]=projections[date]
                a=x[frame.date!=date].astype('f8')
                moments=a.T@a
                for arm,cols in designs.items():
                    w,b=ridge(moments,cols,len(a),DIM)
                    forecast[arm][ii]=x[np.ix_(ii,cols)]@w+b
                    all_weights[f'{date}_{k}_{arm}']=np.r_[b,w].astype('f4')
            for arm,delta in forecast.items():
                if arm in ('O0','O4_prefix','O5_prefix','O6_prefix','hidden','O4_strong','O5_att_prefix'):
                    if arm not in selected:
                        selected[arm]=np.empty((len(rows),50),'f4')
                    selected[arm][:,k]=delta
                for (date,flight),ii in flights.items():
                    e=target[ii];d=delta[ii].astype('f8');s=e-d
                    records.append((fold,date,flight,17,20*(k+1),arm,len(ii),e@e,s@s,d@d,d@e))
            if k in (0,9,24,49): print(fold,k+1,len(rows),flush=True)
        np.savez_compressed(HERE/'weights'/f'h2_fold{fold}.npz',**all_weights)
        np.savez_compressed(HERE/'predictions'/f'h2_fold{fold}.npz',rows=rows,**selected)
    cols='fold date flight seed ms arm n base_sse sse correction_sse alignment'.split()
    d=pd.DataFrame(records,columns=cols)
    d.to_parquet(HERE/'results/h2_flight_lead.parquet',index=False)
    d['horizon']=pd.cut(d.ms,[0,200,500,1000],labels=['near','mid','late'])
    group=d.groupby(['arm','date','flight','horizon'],observed=True)[cols[6:]].sum().reset_index()
    group['rmse']=np.sqrt(group.sse/group.n)
    group['base_rmse']=np.sqrt(group.base_sse/group.n)
    sums=['n','sse','base_sse','alignment','correction_sse']
    days=group.groupby(['arm','date','horizon'],observed=True)[sums].sum().reset_index()
    mac=group.groupby(['arm','date','horizon'],observed=True)[['rmse','base_rmse']].mean().reset_index()
    days=days.merge(mac)
    days['skill']=1-days.sse/days.base_sse
    days.to_csv(HERE/'results/h2_dates.csv',index=False)
    sumrow=days.groupby(['arm','horizon'],observed=True)[sums].sum()
    sumrow['skill']=1-sumrow.sse/sumrow.base_sse
    sumrow['wins']=days.assign(win=days.skill>0).groupby(['arm','horizon'],observed=True).win.sum()
    sumrow['date_rmse']=days.groupby(['arm','horizon'],observed=True).rmse.mean()
    sumrow.to_csv(HERE/'results/h2_summary.csv')


if __name__=='__main__':
    main()
