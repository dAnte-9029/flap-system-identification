from v16 import *
from history import ridge
from frequency import predict
@torch.no_grad()
def main():
    fit.gpu(); b,r=data('train'); phase=grid_phase(r)
    obs=phase[:,26:,0]
    omega=phase[:,:26,1]
    diff=np.angle(np.exp(1j*np.diff(phase[:,:26,0],axis=1)))/(.02*2*np.pi)
    origin=phase[:,25]
    hist=np.column_stack([omega[:,-1],omega[:,-5:].mean(1),omega.mean(1),omega[:,-1]-omega[:,0],diff[:,-5:].mean(1),diff.mean(1),np.sin(origin[:,0]),np.cos(origin[:,0])])
    rows=[]
    for fold in range(3):
        fitids=np.flatnonzero(r.fold!=fold);ix=np.flatnonzero(r.fold==fold)
        clock=pd.read_json(OUT/f'clock{fold}.json',typ='series')
        hz,angle=predict(b['u'][:,:,2],origin,clock)
        target=np.angle(np.exp(1j*(obs-angle)))
        delta=np.zeros((len(ix),50))
        for k in range(50):
            x=np.column_stack([hist,hz[:,k],b['u'][:,26+k,2],b['u'][:,26:27+k,2].mean(1)])
            delta[:,k]=ridge(x[fitids],target[fitids,k])(x[ix])
        st=torch.load(HERE/'weights'/f'{AB_PHASE}_fold{fold}.pt',weights_only=False,map_location='cpu')
        model=wrapper(AB_PHASE,17,st['stats'],clock);model.net.load_state_dict(st['network'])
        h,t=model.encode_inputs(*fit.input_args({key:v[ix] for key,v in b.items()}))
        raw=np.load(PRED/f'{AB_PHASE}_fold{fold}.npz')['pred']
        t[:,:,3:]=model.features(torch.tensor(angle[ix]+delta,device='cuda'))
        pred=torch.cat([model.net(x,u)*model.ys+model.ym for x,u in zip(h.split(256),t.split(256))]).cpu().numpy()
        np.savez_compressed(PRED/f'clock_calibration_fold{fold}.npz',rows=ix,pred=pred,delta=delta.astype('f4'))
        y=b['y'][ix,26:]
        for (day,flight),ii in r.iloc[ix].groupby(['date','flight']).indices.items():
            for lo,hi in ((0,10),(10,25),(25,50),(49,50)):
                sl=slice(lo,hi)
                for name,pr,err in [('original',raw,target[ix]),('calibrated',pred,np.angle(np.exp(1j*(target[ix]-delta))))]:
                    e=(pr[ii,sl]-y[ii,sl])**2
                    rows.append(dict(fold=fold,date=day,flight=flight,first=lo+1,last=hi,name=name,n=len(ii),phase_mae=np.abs(err[ii,sl]).mean(),
                        angular=e[:,:,5:].sum(-1).mean()**.5,**dict(zip(AXES,e.mean((0,1))**.5))))
    pd.DataFrame(rows).to_csv(OUT/'clock_calibration.csv.gz',index=False)
if __name__=='__main__':main()
