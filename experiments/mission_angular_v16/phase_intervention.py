from v16 import *
from pyulog import ULog
def realign(r):
    phi=np.empty((len(r),51),'f4')
    ages=[]
    for log,ii in r.groupby('log').indices.items():
        u=ULog(str(Path('/home/zn/QgcLogs')/log),message_name_filter_list=['wing_phase'])
        d=u.get_dataset('wing_phase').data
        pub=d['timestamp'].astype('i8')
        sample=d.get('timestamp_sample',pub).astype('i8')
        effective=np.maximum(pub,sample)
        assert (np.diff(effective)>=0).all()
        ts=r.iloc[ii].t_us.to_numpy()[:,None]+20000*np.arange(51)
        j=np.searchsorted(effective,ts,'right')-1
        assert (j>=0).all() and (effective[j]<=ts).all()
        phi[ii]=d['phase_rad'][j]
        ages.append((log,len(ii),np.max(ts-pub[j]),np.max(ts-sample[j])))
    np.testing.assert_allclose(phi,grid_phase(r)[:,25:,0],atol=1e-6)
    pd.DataFrame(ages,columns=['log','n','max_publish_age_us','max_sample_age_us']).to_csv(OUT/'phase_alignment.csv',index=False)
    return phi[:,1:]
@torch.inference_mode()
def main():
    fit.gpu()
    b,r=data('dev')
    ids=np.flatnonzero(r.scope=='new_mission')
    r=r.iloc[ids].reset_index(drop=True)
    b={k:v[ids] for k,v in b.items()}
    args=fit.input_args(b)
    truth=torch.as_tensor(realign(r),device='cuda')
    obs=b['y'][:,26:,[4,5,6,7]]
    tables=[]
    for name in (COMBINED,AB_PHASE):
        for seed in SEEDS:
            model=original(name,seed)
            h,tape=model.encode_inputs(*args)
            angle=model.angles(args[2],args[3])
            error=torch.angle(torch.exp(1j*(angle-truth))).abs().cpu().numpy()
            for variant in ('native','constant','oracle','shift+45','shift-45','mask0','mask200','mask500','mask800'):
                t=tape.clone()
                a=angle
                if variant=='constant':a=model.angles(args[2],args[3],hold=True)
                if variant=='oracle':a=truth
                if variant.startswith('shift'):a=angle+np.deg2rad(float(variant[5:]))
                t[:,:,3:]=model.features(a)
                if variant.startswith('mask'):t[:,int(variant[4:])//20:,3:]=0
                pred=torch.cat([model.net(x,u)*model.ys+model.ym for x,u in zip(h.split(256),t.split(256))]).cpu().numpy()
                if variant=='native':np.testing.assert_allclose(pred,archived(name,seed)[ids],atol=1e-5)
                err=np.abs(pred[:,:,[4,5,6,7]]-obs)
                for (day,flight),ii in r.groupby(['date','flight']).indices.items():
                    x=error[ii,:,None];y=err[ii]
                    cov=((x-x.mean(0))*(y-y.mean(0))).mean(0)
                    corr=cov/(x.std(0)*y.std(0)).clip(1e-12)
                    tables.append(pd.DataFrame(dict(model=name,seed=seed,date=day,flight=flight,variant=variant,n=len(ii),axis=np.tile(['vD','p','q','r'],50),
                        ms=np.repeat(20*np.arange(1,51),4),rmse=np.sqrt((y*y).mean(0)).ravel(),native_phase_mae_rad=np.repeat(x.mean(0).ravel(),4),phase_motion_corr=corr.ravel())))
    pd.concat(tables).to_parquet(OUT/'phase.parquet',index=False)
if __name__=='__main__':main()
