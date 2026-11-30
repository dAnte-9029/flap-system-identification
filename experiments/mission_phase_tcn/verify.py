"""Validate the archive bridge, phase values, causal support and optimizer progress."""
from phase_tcn import *
from frequency import predict
from paths import digest
import json

@torch.inference_mode()
def main():
    uuid=gpu()
    b,r=dataset('dev')
    ids=np.linspace(0,len(r)-1,13,dtype=int)
    tiny={k:v[ids].copy() for k,v in b.items()}
    args=input_args(tiny)
    cut={k:v.copy() for k,v in tiny.items()}
    for k in ('y','phase','head'):
        cut[k][:,26:]=np.nan
    for a,c in zip(args,input_args(cut)):assert torch.equal(a,c)
    rec=[]
    for file in sorted((HOME_DIR/'weights').glob('*.pt')):
        name,seed,k=file.stem.split('_');seed=int(seed);k=int(k)
        ck=torch.load(file,map_location='cpu',weights_only=False)
        samples=int(ck['counts'].sum())
        assert samples==min(3200,k)*32+max(0,k-3200)*128
        assert all(int(s['step'])==k for s in ck['optimizer']['state'].values())
        assert 'cpu_rng' in ck and 'cuda_rng' in ck
        model=restore(name,seed,k)
        y=model(*args);diff=0.
        if name=='P0':
            different=[v.clone() for v in args]
            different[3]+=1.25
            assert torch.equal(y,model(*different))
        for t in (1,10,30,49):
            a=[v.clone() for v in args];a[2][:,26+t:]+=.15
            changed=model(*a)
            diff=max(diff,(y[:,:t]-changed[:,:t]).abs().max().item())
            assert (y[:,t:]-changed[:,t:]).abs().max()>1e-7
        assert diff<1e-5
        _,tape=model.encode_inputs(*args)
        _,phase=predict(tiny['u'][:,:,2],tiny['phase'][:,25],None if name=='P4' else ck['clock'])
        if name=='P4':
            origin=tiny['phase'][:,25].astype('float64')
            phase=origin[:,:1]+2*np.pi*origin[:,1:2]*(.02*np.arange(1,51))
        ref=np.stack([np.cos(phase),np.sin(phase),np.cos(2*phase),np.sin(2*phase)],-1)*model.mask4.cpu().numpy()
        err=np.max(np.abs(ref-tape[:,:,3:].cpu().numpy()))
        assert err<2e-5,(name,err)
        rec.append(dict(path=str(file.relative_to(HOME_DIR)),model=name,seed=seed,step=k,samples=samples,
                     unique_windows=(ck['counts']>0).sum(),train_s=ck['train_s'],sha256=digest(file),sampling_sha=ck['sample_sha'],
                     prefix_max=diff,phase_feature_max=err,parameters=sum(p.numel() for p in model.parameters())))
    records=pd.DataFrame(rec)
    assert records.groupby(['seed','step']).sampling_sha.nunique().eq(1).all()
    records.to_csv(RESULT/'checkpoint_checks.csv',index=False)
    cur=pd.concat([pd.read_csv(f) for f in RESULT.glob('P0_*_metrics.csv.gz')])
    old=pd.read_csv(V10/'results/metrics_flight.csv.gz').query("arm=='D2' and schedule=='S0' and model=='TCN' and scope in ['new_mission','G0','sep7_other']")
    pair=cur.merge(old,on=['scope','date','flight','seed','step','horizon'],validate='one_to_one',suffixes=('','_old'))
    cols=AXES+['v_horizontal','v_vec','w_vec','position_vec']
    delta=max((pair[c]-pair[c+'_old']).abs().max() for c in cols)
    assert len(pair)==len(old) and delta<1e-5
    (RESULT/'verification.json').write_text(json.dumps(dict(gpu=uuid,archived_TCN_rows=len(pair),
       P0_archive_max_difference=delta,checkpoint_count=len(rec),max_prefix=records.prefix_max.max(),
       max_phase_disagreement=records.phase_feature_max.max(),future_label_inputs_equal=True),indent=2)+'\n')

if __name__=='__main__':main()
