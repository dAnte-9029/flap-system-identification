"""Common-support, flight/date-equal frozen checkpoint evaluation and checks."""
from diagnostics import HERE,OUT, array,roster,SEEDS,score,summaries,closure,rms
from train_history import HistoryModel
from mechanism import AngularModel
import torch
import pandas as pd
import numpy as np

def main():
    torch.set_num_threads(1)
    frame=roster('dev')
    scores=pd.read_csv(OUT/'baseline.csv.gz').to_dict('records')
    rows=[]; probes=[];closure_rows=[]
    ix=np.arange(0,len(frame),max(1,len(frame)//32))
    for path in sorted((HERE/'predictions').glob('*.npy')):
        if 'fold' in path.name: continue
        name,seed=path.stem.rsplit('_',1)
        pred=np.load(path,mmap_mode='r')
        ck=torch.load(HERE/'weights'/(path.stem+'.pt'),weights_only=False,map_location='cpu')
        st=ck['stats']
        net=AngularModel(name,st) if name.startswith('B') else HistoryModel(name)
        net.load_state_dict(ck['network'])
        check(net,st,ix,pred)
        assert ck['step']==8000 and len(ck['logs'])==20 and all(int(v['step'])==8000 for v in ck['optimizer']['state'].values())
        rows.append(dict(model=name,seed=int(seed),parameters=sum(p.numel() for p in net.parameters()),steps=ck['step']))
        for scope in ('new_mission','G0'):
            f=frame[frame.scope==scope]
            scores.extend(dict(scope=scope,**v) for v in score(pred[f.index],'dev',f,name,int(seed)))
            if name.startswith('B'):
                path_data=np.concatenate([array('dev_y')[f.index,25:26],pred[f.index]],1)
                for k in (5,25,50):
                    err=closure(path_data,k)
                    closure_rows.append(dict(model=name,scope=scope,seed=seed,k=k,roll=rms(err[:,:,0]),pitch=rms(err[:,:,1])))
    for seed in SEEDS:
        ck=torch.load(HERE.parent/'mission_output'/'weights'/f'HistorySkip_{seed}.pt',map_location='cpu',weights_only=False)
        net=HistoryModel('full')
        missing=net.load_state_dict(ck['network'],strict=False)
        assert missing.missing_keys==['mask'] and not missing.unexpected_keys
        check(net,ck['stats'],ix,array(f'dev_HistorySkip_{seed}'))
    for fold in range(3):
        ck=torch.load(HERE/'weights'/f'full_17_fold{fold}.pt',map_location='cpu',weights_only=False)
        probes.extend(dict(fold=fold,**v) for v in ck['probes'])
    replay=torch.load(HERE/'weights'/'full_17.pt',map_location='cpu',weights_only=False)
    probes.extend(dict(fold='all',**v) for v in replay['probes'])
    pd.DataFrame(probes).to_csv(OUT/'gradients.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'training_checks.csv',index=False)
    pd.DataFrame(closure_rows).to_csv(OUT/'candidate_closure.csv',index=False)
    scores=pd.DataFrame(scores)
    scores.to_csv(OUT/'flight.csv.gz',index=False)
    for scope,group in scores.groupby('scope'):
        day,summary=summaries(group)
        day.to_csv(OUT/(scope+'_days.csv'),index=False)
        summary.to_csv(OUT/(scope+'_summary.csv'),index=False)
        print(scope,summary.query("horizon=='wave'")[['model','v_vec','p','w_vec','position_vec']].round(6).to_string(index=False))

def check(net,st,ix,pred):
    u=((array('dev_u')[ix]-st['um'])/st['us']).astype('f4')
    hist=np.concatenate([(array('dev_y')[ix,:26]-st['ym'])/st['ys'],array('dev_head')[ix],u[:,:26]],-1)
    h=torch.tensor(hist,dtype=torch.float32)
    tape=torch.tensor(np.pad(u[:,26:],((0,0),(0,0),(0,4))))
    with torch.no_grad():
        out=net(h,tape)
        np.testing.assert_allclose(out.numpy()*st['ys']+st['ym'],pred[ix],rtol=.0001,atol=.0001)
        tape[:,25:]+=5
        torch.testing.assert_close(net(h,tape)[:,:25],out[:,:25],atol=1e-6,rtol=1e-6)
if __name__=='__main__': main()
