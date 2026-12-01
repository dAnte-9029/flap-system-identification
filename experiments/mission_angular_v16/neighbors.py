"""Compare cross-date conditional neighbors against the same genuinely out-of-date V2."""
import os

from v16 import *
from inputs import physical, angles, rotate
from scipy.spatial.distance import cdist
from scipy.fft import rfft
HORIZONS=((0,10),(10,25),(25,50))
def disjoint(r):
    keep=[]
    for _,g in r.groupby('flight'):
        last=-10**15
        for row in g.sort_values('t_us').itertuples():
            if row.t_us-last>=112*20000:
                keep.append(row.Index)
                last=row.t_us
    return np.sort(keep)


def cache_path(variable, local):
    path = Path(os.environ.get(variable, HERE.parent / local)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Set {variable} to the cache path: {path}")
    return path


@torch.inference_mode()
def innovation(m,r):
    grid = cache_path("MISSION_V9_CACHE", "mission_cross_date/.cache")
    out=np.empty((len(r),26,3,8),'f4')
    for key,ii in r.groupby('key').indices.items():
        with np.load(grid/(key+'.npz')) as f:
            g={k:f[k] for k in ('q','rates','vel','ref','phase')}
        for group in np.array_split(ii,(len(ii)+11)//12):
            t=r.iloc[group].idx.to_numpy()
            orig=(t[:,None]+np.arange(-35,0)).ravel()
            ix=orig[:,None]+np.arange(-25,1)
            psi=angles(g['q'][orig])[2][:,None]
            y,yaw=physical(g,ix,psi)
            head=np.stack([np.sin(yaw-psi),np.cos(yaw-psi)],-1)
            u=np.concatenate([g['ref'][ix-1],np.repeat(g['ref'][orig,None],50,1)],1)
            args=[torch.tensor(a,dtype=torch.float32,device='cuda') for a in (y,head,u,g['phase'][orig])]
            pred=m(*args,None).cpu().numpy()[:,[0,4,9]]
            truth,_=physical(g,orig[:,None]+[1,5,10],psi)
            e=truth-pred
            e[:,:,2:5]=rotate(e[:,:,2:5],-psi)
            e=e.reshape(len(t),35,3,8)
            j=np.arange(-25,1)[:,None]-np.array([1,5,10])+35
            past=e[:,j,np.arange(3)]
            past[:,:,:,2:5]=rotate(past[:,:,:,2:5],angles(g['q'][t])[2][:,None,None])
            out[group]=past
    return out
def distances(values,fit_rows,queries):
    x=values.reshape(len(values),-1)
    fit=x[fit_rows]
    valid=np.isfinite(fit)
    mu=np.where(valid,fit,0).sum(0)/valid.sum(0).clip(1)
    sd=np.sqrt(np.where(valid,(fit-mu)**2,0).sum(0)/valid.sum(0).clip(1))
    active=sd>1e-5
    if not active.any():return np.zeros((len(queries),len(fit_rows)),dtype='f4')
    z=np.nan_to_num(((x[:,active]-mu[active])/sd[active]).astype('f4'))
    a,b=z[queries],z[fit_rows]
    return np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)[None]-2*(a@b.T),0)/active.sum()
def analyze_day(fold,r,day,raw,extras,out,ctx,innov):
    test=np.flatnonzero(r.date==day)
    train=np.flatnonzero(r.date!=day)
    assert not set(r.flight[test])&set(r.flight[train])
    calibration=train[np.linspace(0,len(train)-1,min(96,len(train)),dtype=int)]
    query=np.r_[calibration,test]; nc=len(calibration)
    invalid=r.date.to_numpy()[calibration,None]==r.date.to_numpy()[train]
    x,u,ph=raw
    y=x[:,26:,5:]
    hist=x[:,:26]
    base=[distances(v,train,query) for v in (hist[:,-1],hist,u[:,:26],ph,*extras,innov,ctx)]
    n1,n2,hu,phase,act,air,err,hidden=base
    records=[]; waveform=[]
    for mode,net in out.items():
        future=u[:,26:] if mode=='replay' else np.repeat(u[:,26:27],50,axis=1)
        prefix=0
        details=[]
        donor_rows=[]
        for k in range(50):
            prefix=prefix+distances(future[:,k],train,query)
            n3=(n2+hu)/2
            n4=(2*n3+prefix/(k+1))/3
            n5=(3*n4+phase)/4
            matrices=[n1,n2,n3,n4,n5,(4*n5+act)/5,(4*n5+air)/5,(4*n5+err)/5,hidden]
            groups=[]
            for matrix in matrices:
                d=matrix.copy()
                d[:nc][invalid]=np.inf
                nn=np.argpartition(d,7,axis=1)[:,:8]
                nn=np.take_along_axis(nn,np.argsort(np.take_along_axis(d,nn,axis=1),axis=1),axis=1)
                radii=np.take_along_axis(d,nn,axis=1)
                groups.append((train[nn[nc:]],radii))
            donor_rows.append(np.stack([r.archive_row.to_numpy()[idx] for idx,_ in groups]).astype("i4"))
            for count in (1,4,8):
                allowed=np.stack([dist[nc:,count-1,None]<=np.quantile(dist[:nc,count-1],[.5,.9]) for _,dist in groups])
                common=allowed.all(0)
                for number,(idx,dist) in enumerate(groups,1):
                    donors=idx[:,:count]; samples=y[donors,k]
                    mean=samples.mean(1)
                    std=samples.std(1)
                    local_err=(mean-y[test,k])**2
                    v2err=(net[test,k,5:]-y[test,k])**2
                    details.append(np.stack([local_err,v2err,std**2,(net[test,k,5:]-mean)**2,
                        np.broadcast_to(common[:,0,None],mean.shape),np.broadcast_to(common[:,1,None],mean.shape),
                        np.broadcast_to(allowed[number-1,:,1,None],mean.shape),
                        np.broadcast_to(np.sqrt(dist[nc:,count-1,None]),mean.shape)],-1))
                    if k in (0,10,25) and count==4:
                        end={0:10,10:25,25:50}[k]
                        s=y[donors,k:end]; target=y[test,k:end]
                        mu=s.mean(1)
                        fft=rfft(s-s.mean(2,keepdims=True),axis=2)
                        ft=rfft(target-target.mean(1,keepdims=True),axis=1)
                        fq=np.argmax(np.abs(ft[:,1:]),axis=1)+1
                        phase_at=np.take_along_axis(fft,np.broadcast_to(fq[:,None,None],(len(test),count,1,3)),axis=2)[:,:,0]
                        target_phase=np.take_along_axis(ft,fq[:,None],axis=1)[:,0]
                        quantities=[((s-target[:,None])**2).mean((1,2)),s.var(1).mean(1),
                            ((mu-net[test,k:end,5:])**2).mean(1),np.abs(np.ptp(s,axis=2)-np.ptp(target,axis=1)[:,None]).mean(1),
                            np.abs((np.argmax(np.abs(fft[:,:,1:]),axis=2)+1)-fq[:,None]).mean(1)*50/(end-k),
                            np.abs(np.angle(phase_at*target_phase[:,None].conj())).mean(1),
                            np.abs((s[:,:,-1]-s[:,:,0])-(target[:,-1]-target[:,0])[:,None]).mean(1)/(.02*(end-k-1)),
                            mu.mean(1),target.mean(1),np.square(net[test,k:end,5:]-target).mean(1)]
                        for i,j in enumerate(test):
                            for a,axis in enumerate('pqr'):
                                waveform.append((fold,day,r.flight[j],r.idx[j],mode,number,k+1,end,axis,*[v[i,a] for v in quantities]))
        # lead, neighbor count, representation, window, axis, quantity
        stats=np.array(details,dtype='f4').reshape(50,3,9,len(test),3,8)
        np.savez_compressed(PRED/f'neighbors_{fold}_{day}_{mode}.npz',donor_rows=np.stack(donor_rows),
                            radius=stats[:,:,:,:,0,7],support=stats[:,:,:,:,0,4:7].astype('u1'),rows=r.archive_row.to_numpy()[test])
        for lo,hi in HORIZONS:
            for ci,count in enumerate((1,4,8)):
                for rep in range(9):
                    for flight,ix in r.iloc[test].groupby('flight').indices.items():
                        v=stats[lo:hi,ci,rep][:,ix].reshape(-1,3,8)
                        for threshold,col in [('all',None),('common50',4),('common90',5),('own90',6)]:
                            keep=np.ones(len(v),bool) if col is None else v[:,0,col]>0
                            if not keep.any():continue
                            vals=v[keep].mean(0)
                            for a,axis in enumerate('pqr'):
                                records.append((fold,day,flight,mode,count,rep+1,threshold,lo+1,hi,axis,len(v),keep.sum(),*vals[a,:4],vals[a,7]))
    return records,waveform
def main():
    fit.gpu()
    b,frame=data('train')
    cache14 = cache_path("MISSION_V14_TRAIN_CACHE", "mission_execution_v14/cache/train.npz")
    aux=np.load(cache14)
    records=[];waves=[]
    for fold in range(3):
        z=np.load(PRED/f'{AB_PHASE}_fold{fold}.npz')
        rr=frame.iloc[z['rows']].reset_index().rename(columns={'index':'archive_row'})
        # Require full mature history in one contiguous run of admitted anchors.
        valid=[]
        for _,g in rr.groupby(['flight','segment','key']):
            gg=g.sort_values('idx')
            for part in np.split(gg.index.to_numpy(),np.flatnonzero(np.diff(gg.idx)!=10)+1):
                valid.extend(part[4:])
        eligible=rr.loc[sorted(valid)]
        j=disjoint(eligible)
        r=rr.iloc[j].reset_index(drop=True)
        ids=r.archive_row.to_numpy()
        st=torch.load(HERE/'weights'/f'{AB_PHASE}_fold{fold}.pt',map_location='cpu',weights_only=False)
        m=wrapper(AB_PHASE,17,st['stats'],pd.read_json(OUT/f'clock{fold}.json',typ='series'))
        m.net.load_state_dict(st['network'])
        innovation_features=innovation(m,r)
        raw=(b['y'][ids],b['u'][ids],np.column_stack([np.cos(b['phase'][ids,25,0]),np.sin(b['phase'][ids,25,0]),b['phase'][ids,25,1]]))
        extras=[]
        for keys in (('actuator_servos','actuator_motors','vehicle_rates_setpoint','vehicle_torque_setpoint','rate_ctrl_status'),('airspeed_validated',)):
            v=np.concatenate([aux[key][ids] for key in keys],-1)
            extras.append(np.concatenate([v,np.isfinite(v)],-1))
        for day in r.date.unique():
            rec,w=analyze_day(fold,r,day,raw,extras,{k:z[c][j] for k,c in [('hold','hold'),('replay','pred')]},z['ctx'][j],innovation_features)
            records.extend(rec);waves.extend(w)
            print(fold,day,len(r),flush=True)
    pd.DataFrame(records,columns='fold date flight control k rep threshold first last axis total n knn_mse v2_mse dispersion v2_mean_mse radius'.split()).to_parquet(OUT/'neighbors.parquet',index=False)
    pd.DataFrame(waves,columns='fold date flight idx control rep first last axis pair_mse dispersion v2_mean_mse amplitude_gap frequency_gap phase_gap slope_gap conditional_mean target_mean v2_mse'.split()).to_parquet(OUT/'neighbor_waves.parquet',index=False)
if __name__=='__main__':main()
