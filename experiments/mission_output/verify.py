"""Verify holdout identities, reference scores, and exact causal inference interface."""
from archive import ARCH, fit, torch, input_args
from deploy import VelocityAdapter
from metrics import *
from residual import Inputs
import json

def main():
    fit.gpu()
    tr=roster('train');dev=roster('dev')
    assert set(tr.date).isdisjoint(dev.date) and set(tr.flight).isdisjoint(dev.flight)
    for fold,held in tr.groupby('fold'):
        for name in ('P0','TransformerD1'):
            ck=torch.load(ROOT/'weights'/f'fold{fold}_{name}.pt',map_location='cpu',weights_only=False)
            assert set(ck['dates'])==set(tr.date)-set(held.date) and ck['step']==8000
    scores=pd.read_csv(RESULT/'experts_flight.csv.gz')
    diffs=[]
    for name in MODELS[:4]:
        folder=RESULT if name=='P0' else ROOT.parent/'mission_phase_tcn/results'
        for seed in SEEDS:
            old=pd.read_csv(folder/f'{name}_{seed}_8000_metrics.csv.gz').query("scope=='new_mission'")
            new=scores.query("seed==@seed and model==@name").merge(old,on=['date','flight','horizon'],validate='one_to_one')
            cols=AXES+['v_vec','w_vec','position_vec']
            assert len(new)==34*4
            diffs.append(max(np.abs(new[c+'_x']-new[c+'_y']).max() for c in cols))
    assert max(diffs)<2e-6
    b,r=fit.dataset('dev')
    ids=r.query("scope=='new_mission'").index.to_numpy()[::199]
    args=input_args({k:v[ids] for k,v in b.items()})
    obj=Inputs('dev',array('dev_P0_17'))
    z=obj.features(np.repeat(ids,50),np.tile(np.arange(50),len(ids)))
    w=np.load(ROOT/'weights/Rlinear_all.npz')
    expect=obj.p[ids].copy()
    expect[:,:,2:5]+=(((z-w['xm'])/w['xs'])@w['R4'][:,2:5]*w['ys'][2:5]+w['ym'][2:5]).reshape(-1,50,3)
    with torch.inference_mode():
        m=VelocityAdapter(17).cuda().eval()
        p=m(*args);suffix=args[2].clone();suffix[:,47:]+=1
        perturbed=m(args[0],args[1],suffix,*args[3:])
        future_error=(perturbed[:,:21]-p[:,:21]).abs().max().item()
        diff=np.abs(p.cpu().numpy()-expect).max()
        assert diff<2e-5 and future_error<1e-6
    (RESULT/'verification.json').write_text(json.dumps(dict(reference_score_max_abs=max(diffs),
        archived_adapter_max_abs=float(diff),suffix_prefix_max_abs=future_error,train_dates=12,dev_dates=6),indent=2))
if __name__=='__main__':main()
