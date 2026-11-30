"""Check the trained candidate, public checkpoints and prediction support."""
from archive import ROOT, ARCH, fit, predict, input_args, torch, np, settings
from metrics import score,RESULT,pd
from training import new_model
import json

def main():
    fit.gpu()
    b,r=fit.dataset('dev')
    primary=r.query("scope=='new_mission'")
    expected=pd.read_csv(RESULT/'improvement_flight.csv.gz')
    checks=[]
    for seed in fit.SEEDS:
        for name in ('HistorySkip','ContextSkip'):
            model=new_model(name,seed,settings('D2')[0]).eval()
            a=input_args({k:v[:12] for k,v in b.items()})
            torch.manual_seed(seed)
            init=fit.Predictor(fit.network('P0'),'P0').cuda().eval()
            with torch.inference_mode():
                init_error=(model(*a)-init(*a)).abs().max().item()
            ck=torch.load(ROOT/'weights'/f'{name}_{seed}.pt',map_location='cpu',weights_only=False)
            model.net.load_state_dict(ck['network'])
            with torch.inference_mode():
                pred=model(*a)
                u=a[2].clone();u[:,36:]+=2
                changed=model(a[0],a[1],u,*a[3:])
                prefix=(changed[:,:10]-pred[:,:10]).abs().max().item()
            assert init_error==0 and prefix==0 and ck['step']==8000
            output=predict(model,b)
            np.save(ARCH/f'dev_{name}_{seed}.npy',output)
            parsed=pd.DataFrame(score(output[primary.index],'dev',primary,name,seed))
            old=expected.query("model==@name and seed==@seed")
            rows=parsed.merge(old,on=['date','flight','horizon'],validate='one_to_one')
            diff=(rows.v_vec_x-rows.v_vec_y).abs().max()
            assert len(rows)==136 and diff<1e-6
            checks.append(dict(name=name,seed=seed,init_error=init_error,suffix_prefix=prefix,score_diff=diff))
    (RESULT/'candidate_checks.json').write_text(json.dumps(checks,indent=2))
if __name__=='__main__':main()
