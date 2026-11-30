"""Run the pre-registered frozen inference. CUDA visibility is restricted before import."""
import os
os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES']='0'
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path
import torch
from catalog import BASE,CACHE,HERE,REPO,RESULT,SETTINGS,SEEDS,digest
from support import *
sys.path.insert(0,str(HERE.parent/'mission_objective'))
from compare import load_predictor

torch.set_num_threads(1)
# Match archived CPU attention numerics on the same causal mask.
torch.backends.mha.set_fastpath_enabled(False)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False


def locked_models():
    lock=json.loads((RESULT/'lock.json').read_text())
    for p,h in lock['sha256'].items():
        assert digest(REPO/p)==h,p
    assert torch.cuda.device_count()==1
    gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    prop=torch.cuda.get_device_properties(0)
    assert str(prop.uuid).lower().removeprefix('gpu-')==gpu.lower().removeprefix('gpu-'),(prop.uuid,gpu)
    models={}
    for ck in pd.read_csv(RESULT/'checkpoints.csv').itertuples():
        assert digest(REPO/ck.path)==ck.sha256
        net,s=load_predictor(ck.model,ck.loss,ck.schedule,ck.seed)
        sc=[x.numpy().copy() for x in s]
        if models:
            assert all(np.array_equal(x,y) for x,y in zip(sc,stats))
        else:stats=sc
        models[ck.model,ck.seed]=net.to('cuda:0').eval()
    return models,stats,gpu


def clock(clock,h,u,o):
    demand=torch.cat((h[:,-clock.delay:,-1],u[:,:-clock.delay,2]),1)
    thrust=demand.double()*clock.scale+clock.mean
    hz=o[:,1:2].double()*clock.free+(clock.bias+clock.gain*thrust)@clock.impulse.T
    prev=torch.cat((o[:,1:2],hz[:,:-1]),1)
    phase=o[:,:1]+torch.cumsum((np.pi*clock.dt)*(hz+prev),dim=1)
    return hz.cpu().numpy(),phase.cpu().numpy()


def circ(theta):
    return np.abs(np.arctan2(np.sin(theta),np.cos(theta)))*180/np.pi


def rms(x,axis):
    return np.sqrt(np.mean(np.square(x),axis=axis,dtype=np.float64))


def write_stage(folder,tables):
    folder.mkdir(exist_ok=True,parents=True)
    for name,rows in tables.items():
        table=pd.concat(rows,ignore_index=True) if isinstance(rows[0],pd.DataFrame) else pd.DataFrame(rows)
        table.to_csv(folder/(name+'.csv.gz'),index=False)


def selected_windows(ro):
    out={}
    for domain,g in ro[ro.domain!='TRAIN'].groupby('domain'):
        date=sorted(g.date.unique())[g.date.nunique()//2]
        day=g[g.date==date]
        flight=sorted(day.flight.unique())[day.flight.nunique()//2]
        rows=day[day.flight==flight].sort_values('t_us')
        out[domain]=(flight,int(rows.iloc[len(rows)//2].t_us))
    return out


def to_gpu(x):
    return torch.from_numpy(np.ascontiguousarray(x)).to('cuda:0')


@torch.inference_mode()
def run(part):
    ro=roster()
    models,stats,gpu=locked_models()
    rep=selected_windows(ro)
    ro=ro[ro.domain.eq('G0') if part=='g0' else ~ro.domain.eq('G0')]
    tbl={k:[] for k in ['metrics','bands','clock','windows_diagnostics','waveforms']}
    costs=[]
    for j,(group,g) in enumerate(ro.groupby(ID,sort=True)):
        domain,date,flight,task=group
        info=dict(zip(ID,group))
        n=len(g)
        meta=dict(**info,n=n)
        origin_idx=g.idx.to_numpy()
        with np.load(CACHE/(g.key.iloc[0]+'.npz')) as data:c=dict(data)
        h,u,o,psi,y0=inputs(c,origin_idx,stats)
        y,pos,ph=labels(c,origin_idx,psi)
        wd=g[['domain','date','flight','task','t_us','history','config']].reset_index(drop=True).copy()
        for k,v in distribution(c,origin_idx,y,y0).items():wd[k]=v
        if domain=='TRAIN':
            tbl['windows_diagnostics'].append(wd);continue
        assert np.isfinite(h).all() and np.isfinite(u).all() and np.isfinite(pos).all() and np.isfinite(y).all() and np.isfinite(ph).all()
        h,u,o=map(to_gpu,[h,u,o])
        theta=ph[:,:,0].astype('f8')
        xi=to_gpu(np.stack([np.cos(theta),np.sin(theta),np.cos(2*theta),np.sin(2*theta)],-1).astype('f4'))
        freq,angle=clock(models['Transformerphase',17].clock,h,u,o)
        initial=o.cpu().numpy()
        output_phase=models['Transformerphase',17].clock(h[:1],u[:1],o[:1]).cpu().numpy()
        assert np.allclose(output_phase[0,:,0],np.cos(angle[0]),atol=1e-6)
        for case,f,a in [('thrust_clock',freq,angle),('frequency_hold',np.broadcast_to(initial[:,1:2],freq.shape),
                         initial[:,:1]+.04*np.pi*np.arange(1,51)*initial[:,1:2])]:
            delta=f-ph[:,:,1]
            e1,e2=circ(a-theta),circ(2*(a-theta))
            for k in range(50):
                tbl['clock'].append(dict(**meta,clock=case,step=k+1,freq_rmse=rms(delta[:,k],0),
                           phase1_deg=e1[:,k].mean(),phase2_deg=e2[:,k].mean(),mean_freq_rmse=rms(delta.mean(1),0)))
            if case=='thrust_clock':
                wd['clock_rmse']=rms(delta,1);wd['phase1_mae_deg']=e1.mean(1);wd['phase2_mae_deg']=e2.mean(1)
        truth_disp=(.02*rotate(y[:,:,2:5],-psi)).cumsum(1)
        wd['true_velocity_position_wave']=np.sqrt(((truth_disp-pos)**2).sum(2).mean(1))
        wd['true_velocity_position_1s']=np.linalg.norm((truth_disp-pos)[:,-1],axis=1)
        base=np.broadcast_to(y0[:,None],y.shape)
        def save(name,seed,pred):
            assert pred.shape==y.shape and np.isfinite(pred).all()
            rows,bands=score(pred,y,pos,psi,fixed_position=name=='HoldState')
            ids=dict(**meta,model=name,seed=seed)
            tbl['metrics'].extend([dict(**ids,**r) for r in rows])
            tbl['bands'].extend([dict(**ids,**r) for r in bands])
            if name in ('Transformerphase','Transformer','PhaseOracle'):
                for axis,col in [('vD',4),('q',6)]:
                    wd[f'{name}_{axis}_{seed}']=rms(pred[:,:,col]-y[:,:,col],1)
            sel=rep[domain]
            if seed==17 and name in ('Transformerphase','Transformer','AngTanh','M5') and flight==sel[0] and sel[1] in set(g.t_us):
                ix=np.flatnonzero(g.t_us.to_numpy()==sel[1])[0]
                for k in range(50):
                    vals={ax:pred[ix,k,i] for i,ax in enumerate(AXES)}
                    vals.update({'observed_'+ax:y[ix,k,i] for i,ax in enumerate(AXES)})
                    tbl['waveforms'].append(dict(**ids,t_us=sel[1],step=k+1,predicted_hz=freq[ix,k],measured_hz=ph[ix,k,1],
                        clock_phase=angle[ix,k],measured_phase=theta[ix,k],**vals))
        save('HoldState',0,base);save('ConstantVelocity',0,base)
        for (name,seed),net in models.items():
            pieces=[];oracle=[]
            for a in range(0,n,256):
                s=slice(a,a+256)
                pieces.append(net(h[s],u[s],o[s]).cpu().numpy())
                if name=='Transformerphase':
                    out=net.net(h[s],torch.cat([u[s],xi[s]],dim=-1))[:,:,:8]*net.scale+net.mu
                    oracle.append(out.cpu().numpy())
            save(name,seed,np.concatenate(pieces))
            if oracle:save('PhaseOracle',seed,np.concatenate(oracle))
            if part=='g0' and not j:
                for _ in range(5):net(h[:1],u[:1],o[:1])
                torch.cuda.synchronize()
                elapsed=[]
                for _ in range(40):
                    start=time.perf_counter_ns()
                    net(h[:1],u[:1],o[:1])
                    torch.cuda.synchronize()
                    elapsed.append((time.perf_counter_ns()-start)/1e6)
                costs.append(dict(model=name,seed=seed,parameters=sum(p.numel() for p in net.parameters()),
                                  gpu_uuid=gpu,device=torch.cuda.get_device_name(0),repeats=40,p50_ms=np.median(elapsed),p90_ms=np.quantile(elapsed,.9)))
        tbl['windows_diagnostics'].append(wd)
        if j%30==0:print(j,domain,flight,n,flush=True)
    write_stage(RESULT/part,tbl)
    if costs:pd.DataFrame(costs).to_csv(RESULT/'cost.csv',index=False)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('part',choices=['g0','transfer'])
    args=p.parse_args()
    if args.part=='transfer':
        from aggregate import verify_g0
        verify_g0()
    run(args.part)
