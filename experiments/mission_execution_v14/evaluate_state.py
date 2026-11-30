"""Physical-unit paired evaluation and checkpoint replay on the frozen roster."""
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from execution_model import StateModel,HistoryModel,torch
from train_history import settings
from execution_screen import HERE, extras,np,pd,roster,array,AXES
from metrics import score,summaries,SEEDS
from archive import network

def main():
    torch.set_num_threads(1)
    frame=roster('dev')
    y=array('dev_y')
    act,_=extras('dev')
    primary=frame.query("scope=='new_mission'")
    assert len(primary)==15727 and primary.flight.nunique()==34 and primary.date.nunique()==5
    rows=[]; costs=[];trans=[]; waves={}
    # Choose examples by measured within-window roll-rate change independently of predictions.
    strength=np.abs(np.diff(y[primary.index,25:,5],axis=1)).max(1)
    ix=primary.index[np.argsort(strength)[(np.array([.50,.95])*(len(strength)-1)).astype(int)]].to_numpy()
    checks=primary.index[::max(1,len(primary)//40)].to_numpy()
    paths=[(m,s,None) for m in ('HistorySkip','P0') for s in SEEDS]
    for p in sorted((HERE/'predictions').glob('*.npy')):
        name,seed=p.stem.rsplit('_',1)
        paths.append((name,int(seed),p))
    for m,s,path in paths:
        if path:
            pred=np.load(path,mmap_mode='r')
            ck=torch.load(HERE/'weights'/(path.stem+'.pt'),map_location='cpu',weights_only=False)
            assert ck['step']==8000 and len(ck['logs'])==20 and all(int(v['step'])==8000 for v in ck['optimizer']['state'].values())
            normal=ck['extra_stats']
            net=StateModel(ck['kind'],len(normal.get('mean',[]))).eval()
            net.load_state_dict(ck['network'])
            extra=np.nan_to_num((act[checks]-normal['mean'])/normal['scale']).astype('f4') if normal else np.empty((len(checks),26,0),'f4')
            st=ck['stats']
        else:
            pred=array(f'dev_{m}_{s}')
            p=HERE.parent/'mission_output'/'weights'/(f'HistorySkip_{s}.pt' if m=='HistorySkip' else f'P0_{s}_8000.pt')
            ck=torch.load(p,map_location='cpu',weights_only=False)
            net=HistoryModel('full') if m=='HistorySkip' else network('P0')
            missing=net.load_state_dict(ck['network'],strict=False)
            assert not missing.unexpected_keys and missing.missing_keys==(['mask'] if m=='HistorySkip' else [])
            st=settings('D2')[0]
            extra=None
        u=((array('dev_u')[checks]-st['um'])/st['us']).astype('f4')
        h=torch.tensor(np.concatenate([(y[checks,:26]-st['ym'])/st['ys'],array('dev_head')[checks],u[:,:26]],-1),dtype=torch.float32)
        tape=torch.tensor(np.pad(u[:,26:],((0,0),(0,0),(0,4))))
        args=[h,tape]+([] if extra is None else [torch.tensor(extra)])
        with torch.inference_mode():
            actual=net(*args)
            replay=np.max(np.abs(actual.numpy()*st['ys']+st['ym']-pred[checks]))
            assert replay<.0002,replay
            perturbed=tape.clone()
            perturbed[:,25:]+=3
            torch.testing.assert_close(net(h,perturbed,*args[2:])[:,:25],actual[:,:25],atol=2e-6,rtol=1e-6)
            single=[a[:1] for a in args]
            for _ in range(8):net(*single)
            times=[]
            for _ in range(80):
                tick=time.perf_counter_ns()
                net(*single)
                times.append((time.perf_counter_ns()-tick)/1e6)
        costs.append(dict(model=m,seed=s,cpu_one_window_ms=np.median(times),parameters=sum(p.numel() for p in net.parameters()),max_replay_error=replay,init_diff=ck.get('init_diff')))
        for scope in ('new_mission','G0'):
            f=frame[frame.scope==scope]
            rows.extend(dict(scope=scope,**v) for v in score(pred[f.index],'dev',f,m,s))
            for (date,flight),g in f.groupby(['date','flight']):
                observed=y[g.index,25:]
                delta=np.diff(observed,axis=1)
                pred_delta=np.diff(np.concatenate([observed[:,:1],pred[g.index]],1),axis=1)
                err=pred_delta-delta
                for label,e in [('all',err),('large_change',np.where(np.abs(delta)>=np.quantile(np.abs(delta),.9,axis=(0,1)),err,np.nan))]:
                    trans.append(dict(scope=scope,model=m,seed=s,date=date,flight=flight,subset=label,**dict(zip(AXES,np.sqrt(np.nanmean(e**2,axis=(0,1)))))))
        if s==17:waves[m]=pred[ix]
    results=HERE/'results'
    flights=pd.DataFrame(rows)
    flights.to_csv(results/'flight.csv.gz',index=False)
    metrics=AXES+['v_vec','w_vec','position_vec']
    paired=[]
    for scope,g in flights.groupby('scope'):
        daily=g.groupby(['model','seed','date','horizon'])[metrics].mean().reset_index()
        seeded=daily.groupby(['model','seed','horizon'])[metrics].mean().reset_index()
        for level,table,keys in [
            ('flight',g,['seed','date','flight','horizon']),
            ('date',daily,['seed','date','horizon']),
            ('seed',seeded,['seed','horizon'])]:
            reference=table.query("model=='HistorySkip'").set_index(keys)[metrics]
            for model,part in table.groupby('model'):
                delta=part.set_index(keys)[metrics]-reference
                paired.append(delta.reset_index().assign(scope=scope,level=level,model=model))
    pd.concat(paired,ignore_index=True).to_csv(results/'paired_delta_vs_V1.csv.gz',index=False)
    for scope,g in flights.groupby('scope'):
        days,summary=summaries(g)
        days.to_csv(results/f'{scope}_days.csv',index=False)
        summary.to_csv(results/f'{scope}_summary.csv',index=False)
        print(scope,summary.query("horizon=='wave'")[['model','v_vec','w_vec','roll','p','position_vec']].round(6).to_string(index=False))
    pd.DataFrame(costs).to_csv(results/'checks_cost.csv',index=False)
    pd.DataFrame(trans).to_csv(results/'increment_flight.csv.gz',index=False)
    fig,axes=plt.subplots(4,2,figsize=(11,10),sharex=True)
    for col,idx in enumerate(ix):
        for row,k in enumerate((0,3,4,5)):
            ax=axes[row,col]
            tm=.02*np.arange(1,51)
            ax.plot(tm,y[idx,26:,k],label='observed',color='black',lw=2)
            for m,p in waves.items():ax.plot(tm,p[col,:,k],label=m,lw=1)
            ax.set_ylabel(AXES[k]);ax.grid(alpha=.25)
        axes[0,col].set_title(f'{frame.date[idx]}, row {idx}')
        axes[-1,col].set_xlabel('lead (s)')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=4)
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(results/'waveforms.png',dpi=145)
if __name__=='__main__':main()
