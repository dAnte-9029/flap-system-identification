"""Offline-only phase interventions, observed-frequency bands and G0 diagnostics."""
from scipy.fft import dct
from phase_tcn import *
from compare import load_predictor
from catalog import SETTINGS
import json

SPIKE=1.444145
LARGE=1.003809
SCENARIOS={'normal','oracle','hold','origin_plus','origin_minus','F1_plus','F2_plus'}

@torch.inference_mode()
def prediction(name,seed,k,b,scenario='normal'):
    if name.startswith('D0_'):
        key=name[3:]
        loss,sc=SETTINGS[key]
        net,_=load_predictor(key,loss,sc,seed)
        model=Deploy(net.net,key,'D0',*settings('D0')).cuda().eval()
    else:model=restore(name,seed,k)
    args=input_args(b)
    blocks=[]
    for i in range(0,len(b['y']),256):
        a=[v[i:i+256] for v in args]
        if scenario=='normal':
            blocks.append(model(*a))
            continue
        h,un=model.prepare(*a)
        angle=model.angles(a[2],a[3],hold=scenario=='hold')
        if scenario=='oracle':angle=tensor(b['phase'][i:i+256,26:,0]).double()
        sign=-1 if scenario=='origin_minus' else 1
        d1=sign*np.pi/2 if scenario in ('origin_plus','origin_minus','F1_plus') else 0
        d2=sign*np.pi if scenario in ('origin_plus','origin_minus','F2_plus') else 0
        tape=torch.cat([un,model.features(angle,d1,d2)],-1)
        blocks.append(model.net(h,tape)*model.ys+model.ym)
    return torch.cat(blocks).cpu().numpy()

def activity(b):
    return np.ptp(b['u'][:,26:],axis=1)

def distribution(b,r):
    out=[]
    for (date,flight),ix in r.groupby(['date','flight']).indices.items():
        y=b['y'][ix,26:]
        v={'date':date,'flight':flight,'windows':len(ix)}
        for j,axis in enumerate(('p','q','r'),5):
            x=y[:,:,j]
            v.update({axis+'_rms':np.sqrt(np.mean(x**2)),axis+'_abs95':np.quantile(np.abs(x),.95)})
        dp=np.diff(b['y'][ix,25:,5],axis=1)
        v.update(spike_rate=(np.abs(dp)>=SPIKE).mean(),large_rate=(np.abs(y[:,:,5])>=LARGE).mean(),
                 p_ge11=(dct(y[:,:,5],norm='ortho',axis=1)[:,22:]**2).sum(1).mean()/50)
        out.append(v)
    pd.DataFrame(out).to_csv(RESULT/'training_rotation_distribution.csv',index=False)

def main():
    gpu()
    tr,rt=dataset('train')
    distribution(tr,rt)
    edges=np.quantile(activity(tr),[1/3,2/3],axis=0)
    del tr
    b,r=dataset('dev')
    r=r.copy()
    for j,col in enumerate(['roll_activity','pitch_activity','thrust_activity']):
        r[col]=np.searchsorted(edges[:,j],activity(b)[:,j])
    (RESULT/'activity_edges.json').write_text(json.dumps(edges.tolist())+'\n')
    y=b['y'][:,26:];pf=b['phase'][:,26:,1].mean(1)
    masks=[np.abs(np.arange(50)[None,:]*.5-h*pf[:,None])<=1 for h in (1,2)]
    large=np.abs(y[:,:,5])>=LARGE
    spike=np.abs(np.diff(b['y'][:,25:,5],axis=1))>=SPIKE
    locked=json.loads((RESULT/'selection.json').read_text())['selected']
    specs=[(n,4800,'normal') for n in VARIANTS if checkpoint(n,17,4800).exists()]
    specs.extend(('P1',4800,s) for s in sorted(SCENARIOS-{'normal'}))
    specs.extend((n,k,'normal') for n,k in [(locked,8000),('TransformerD2',8000),('TransformerD1',8000),
                 ('TransformerD2',4800),('D0_TCN',3200),('D0_Transformerphase',3200)])
    measures=[];leads=[];events=[];waveforms=[]
    for name,k,scenario in specs:
        for seed in SEEDS:
            key=dict(model=name,seed=seed,step=k,scenario=scenario)
            pred=prediction(name,seed,k,b,scenario)
            residual=pred-y
            err=residual.astype('f8')**2
            coeff=dct(residual[:,:,[4,5,6]],axis=1,norm='ortho')**2/50
            bands=np.stack([(coeff*m[:,:,None]).sum(1) for m in masks],1)
            rm_cols=AXES+['v_vec','w_vec']
            energies=np.concatenate([err,err[:,:,2:5].sum(-1,keepdims=True),err[:,:,5:8].sum(-1,keepdims=True)],-1)
            for (scope0,date,flight),ix in r.groupby(['scope','date','flight']).indices.items():
                for lead,row in enumerate(np.sqrt(energies[ix].mean(0)),1):
                    leads.append(dict(**key,scope=scope0,date=date,flight=flight,lead=lead,n=len(ix),**dict(zip(rm_cols,row))))
                if scope0=='G0' and scenario=='normal':
                    for tag,mask in [('all',np.ones_like(spike[ix])),('spike',spike[ix]),('large',large[ix]),('ordinary',~(spike[ix]|large[ix]))]:
                        val=err[ix][mask]
                        events.append(dict(**key,date=date,flight=flight,subset=tag,target_samples=int(mask.sum()),
                                           p=np.sqrt(val[:,5].mean()) if len(val) else np.nan,
                                           r=np.sqrt(val[:,7].mean()) if len(val) else np.nan))
            for field in ['config','roll_activity','pitch_activity','thrust_activity']:
                for (s,date,flight,group),ix in r.groupby(['scope','date','flight',field]).indices.items():
                    rec=dict(**key,scope=s,date=date,flight=flight,field=field,group=group,n=len(ix))
                    rec.update(zip(rm_cols,np.sqrt(energies[ix].mean((0,1)))))
                    rec.update({f'{axis}_F{h+1}':bands[ix,h,j].mean() for h in (0,1) for j,axis in enumerate(['vD','p','q'])})
                    measures.append(rec)
            if name in ('P0','P1',locked) and scenario=='normal' and seed==17:
                for date,g in r[r.scope=='new_mission'].groupby('date'):
                    i=g.sort_values(['flight','t_us']).index[len(g)//2]
                    for lead in range(50):
                        waveforms.append(dict(**key,date=date,flight=r.flight[i],origin_us=r.t_us[i],lead=lead+1,
                                        **dict(zip(AXES,pred[i,lead])),**{'true_'+a:y[i,lead,j] for j,a in enumerate(AXES)}))
        print(name,k,scenario,flush=True)
    for name,values in [('diagnostics_by_group',measures),('lead_rmse',leads),('G0_events',events),('waveforms',waveforms)]:
        pd.DataFrame(values).to_csv(RESULT/(name+'.csv.gz'),index=False)

if __name__=='__main__':main()
