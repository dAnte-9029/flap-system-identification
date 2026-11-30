"""Common support tables, cross-flight checkpoint selection, costs and per-flight pairing."""
import json
import argparse
import numpy as np
import pandas as pd
import torch
from engine import (AXES,BASE,HERE,LOGS,MAIN,METRICS,RESULTS,SEEDS,STEPS,V7,WEIGHTS,
                    identifier,make,predict,uses_phase,v7)
import importlib.util
spec=importlib.util.spec_from_file_location('v7_checkpoint_selection',V7/'summarize.py')
selection=importlib.util.module_from_spec(spec)
spec.loader.exec_module(selection)
pareto,lofo=selection.pareto,selection.lofo
from eval_phase import timing
from common import groups

KEY=['model','loss','schedule','seed','step','flight','horizon']
ALLMETRICS=['v_horizontal',*METRICS]
REF_MODELS=MAIN+('GRU','GRUphase')


def data():
    base=pd.read_csv(V7/'results/per_flight.csv')
    base=base[base.model.isin(REF_MODELS)].assign(loss='L0',schedule='S0',source='v7')
    files=sorted(RESULTS.glob('flight_*.csv'))
    if not files: return pd.read_csv(RESULTS/'per_flight.csv.gz')
    new=pd.concat([pd.read_csv(f) for f in files],ignore_index=True).assign(source='v8')
    append=[]
    for (model,loss,schedule),g in new.groupby(['model','loss','schedule']):
        if g.step.min()==2000:
            prefix=base[(base.model==model)&(base.step<=1600)&base.seed.isin(g.seed.unique())].copy()
            append.append(prefix.assign(loss=loss,schedule=schedule,source='v7_shared_prefix'))
    frame=pd.concat([base,new,*append],ignore_index=True)
    assert not frame.duplicated(KEY).any()
    return frame


def tables(frame):
    frame.sort_values(KEY).to_csv(RESULTS/'per_flight.csv.gz',index=False)
    summary=frame.groupby(['model','loss','schedule','step','horizon'])[ALLMETRICS].mean().reset_index()
    summary.to_csv(RESULTS/'summary.csv',index=False)
    frame.groupby(['model','loss','schedule','seed','step','horizon'])[ALLMETRICS].mean().to_csv(RESULTS/'per_seed.csv')
    wave=frame[frame.horizon=='wave'].copy()
    reference=wave.query("model=='M5' and loss=='L0' and schedule=='S0' and step==3200")
    wave['model']=wave.model+'_'+wave.loss+'_'+wave.schedule
    choices,held=lofo(wave,reference)
    choices.to_csv(RESULTS/'lofo.csv',index=False)
    held.to_csv(RESULTS/'held.csv',index=False)
    p=summary[summary.horizon=='wave'].copy()
    p['nondominated']=pareto(p)
    p.to_csv(RESULTS/'pareto.csv',index=False)
    j=frame.merge(frame.query("loss=='L0' and schedule=='S0'"),on=['model','step','horizon','seed','flight'],
                  suffixes=('','_original'),validate='many_to_one')
    j[ALLMETRICS]=j[ALLMETRICS].to_numpy()-j[[c+'_original' for c in ALLMETRICS]].to_numpy()
    j[KEY+ALLMETRICS].to_csv(RESULTS/'paired_to_original.csv.gz',index=False)


class Forecast(torch.nn.Module):
    def __init__(self,net,clock,s):
        super().__init__()
        self.net=net; self.clock=clock
        self.register_buffer('mu',s[0]); self.register_buffer('scale',s[1])
    def forward(self,h,u,o):
        if self.clock is not None: u=torch.cat((u,self.clock(h,u,o)),dim=-1)
        return self.net(h,u)[:,:,:8]*self.scale+self.mu


def restore(model,loss,schedule,seed,step):
    if model in REF_MODELS and loss=='L0' and (schedule=='S0' or step<=1600):
        return v7.restore(model,seed,step)
    ck=torch.load(WEIGHTS/f'{identifier(model,loss,schedule,seed)}_{step}.pt',map_location='cpu',weights_only=True)
    assert (ck['model'],ck['loss'],ck['schedule'],ck['seed'],ck['step'])==(model,loss,schedule,seed,step)
    net=make(model).eval()
    net.load_state_dict(ck['network'])
    return net,ck


def load_predictor(model,loss,schedule,seed,step=3200):
    net,ck=restore(model,loss,schedule,seed,step)
    stats=ck['stats']
    clock=v7.prior.PhaseClock(stats) if uses_phase(model) else None
    return Forecast(net,clock,stats).eval(),stats


@torch.inference_mode()
def cost_and_checks(frame):
    (tr,val),s=v7.prior.load_split('cpu')
    clock=v7.prior.PhaseClock(s)
    cost=[]; evalcheck=[]; bins=[]
    event_loss=json.loads((V7/'results/p_thresholds.json').read_text())
    spike=(val['y'][:,25:,5].diff(dim=1).abs()>=event_loss['abs_grid_delta_p_rad_s']).numpy()
    high=(val['y'][:,26:,5].abs()>=event_loss['abs_p_rad_s']).numpy()
    for (m,l,sc,sd),g in frame.groupby(['model','loss','schedule','seed']):
        assert set(g.step)==set(STEPS) and len(g)==8*4*4
        net,ck=restore(m,l,sc,int(sd),3200)
        sys=Forecast(net,clock if uses_phase(m) else None,s).eval()
        cost.append(dict(model=m,loss=l,schedule=sc,seed=sd,parameters=sum(p.numel() for p in net.parameters()),
                         training_s=ck['seconds'],**timing(sys,val)))
        if m in MAIN and l=='L0' and sc=='S0':
            for step in STEPS:
                n,copy=restore(m,l,sc,int(sd),step)
                tape=v7.plan(m,val,clock)
                out=predict(n,val,tape)*s[1]+s[0]
                from common import full_scores
                actual=pd.DataFrame(full_scores(out.numpy(),val,m,'logged')).set_index(['flight','horizon'])[ALLMETRICS]
                expected=g[g.step==step].set_index(['flight','horizon'])[ALLMETRICS].loc[actual.index]
                diff=(actual-expected).abs().max().max()
                assert diff<2e-6
                evalcheck.append(dict(model=m,seed=sd,step=step,max_abs=diff))
        # Check matched sampling at the end of both continuation arms.
        if l=='L0' and sc!='S0':
            for step in (2000,2400,2800,3200):
                c=torch.load(WEIGHTS/f'{identifier(m,l,sc,sd)}_{step}.pt',weights_only=True,map_location='cpu')
                old=torch.load(v7.path(m,int(sd),step),weights_only=True,map_location='cpu')
                assert torch.equal(c['sampler_rng'],old['sampler_rng'])
                assert torch.equal(c['cpu_rng'],old['cpu_rng']) and torch.equal(c['cuda_rng'],old['cuda_rng'])
        if m.startswith(('TCN','Transformer')):
            h=val['x'][:8,:26]; u=val['future'][:8]; o=val['origin_phase_hz'][:8]
            for k in (1,10,31,49):
                u2=u.clone(); u2[:,k:]+=1.75
                torch.testing.assert_close(sys(h,u,o)[:,:k],sys(h,u2,o)[:,:k],atol=4e-6,rtol=2e-6)
        if m=='AngTanh':
            pred=predict(net,val,v7.plan(m,val,clock))*s[1]+s[0]
            err=(pred[:,:,5]-val['y'][:,26:,5]).numpy()
            for flight,idx in groups(val):
                for name,mask in [('spike',spike),('large_nonspike',high&~spike),('ordinary',~high&~spike)]:
                    bins.append(dict(model=m,loss=l,schedule=sc,seed=sd,flight=flight,kind=name,
                                     n=mask[idx].sum(),p_rmse=np.sqrt(np.mean(err[idx][mask[idx]]**2))))
    pd.DataFrame(cost).to_csv(RESULTS/'cost.csv',index=False)
    pd.DataFrame(evalcheck).to_csv(RESULTS/'s0_archive_check.csv',index=False)
    pd.DataFrame(bins).to_csv(RESULTS/'p_regimes.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--final',action='store_true')
    args=p.parse_args(); torch.set_num_threads(1)
    frame=data()
    if args.final:
        tables(frame); cost_and_checks(frame)
    else:
        print(frame.query("step==3200 and horizon=='wave'").groupby(['model','loss','schedule'])[
            ['v_horizontal','vD','v_vec','w_vec','position_vec']].mean().round(5).to_string())
