from evaluation import *
from benchmark import load
from verify_models import support
from nearfield import frozen
import hashlib
def audit():
    torch.set_num_threads(1)
    rec=[]
    train=v16.roster('train')
    for seed in SEEDS:
        p0=checkpoint(OUT.parent/'mission_output/weights'/f'P0_{seed}_8000.pt')
        ref=checkpoint(V19/'weights'/f'joint_direct_{seed}.pt')
        for arm,path in [('Base',OUT.parent/'mission_output/weights'/f'P0_{seed}_8000.pt'),
                ('A',OUT.parent/'mission_output/weights'/f'HistorySkip_{seed}.pt'),
                ('AC',V15/'weights'/f'HistorySkipPhase_{seed}_8000.pt'),
                ('C',OUT.parent/'mission_phase_tcn/weights'/f'P2_{seed}_8000.pt'),
                ('TransformerD2',OUT.parent/'mission_phase_tcn/weights'/f'TransformerD2_{seed}_8000.pt')]:
            ck=checkpoint(path)
            assert ck['step']==8000 and ck['seed']==seed
            for key in ('ym','ys','um','us','weights'):
                if 'stats' in ck: np.testing.assert_allclose(ck['stats'][key],ref['stats'][key])
            if 'sample_sha' in ck: assert ck['sample_sha']==ref['sample_sha']
            rec.append((arm,seed,'dev',str(path.relative_to(OUT.parent)),ck['step'],'sample_sha' in ck))
        for arm in ('Full','mlp','wide','GRUcontext','Transformer','GRU','LSTM','MLP','M5','V2','TransformerD2','Base','C'):
            m,path,_=load(arm,seed)
            r=v16.roster('dev').query("scope=='new_mission'")
            src=arrays('dev')
            ix=np.arange(len(r))[::257]
            a=args(src,r.index[ix])
            with torch.inference_mode():
                output=m(*a).numpy()
                expected=predictions('dev',arm,seed,None,r)[ix]
                np.testing.assert_allclose(output,expected,atol=5e-5,rtol=1e-5)
                changed=list(a)
                changed[2]=a[2].clone()
                changed[2][:,40:]+=m.us*3
                np.testing.assert_allclose(m(*changed)[:,:14].numpy(),output[:,:14],atol=1e-6)
        for fold in range(3):
            ref=checkpoint(v16.HERE/'weights'/f'{v16.AB_PHASE}_fold{fold}.pt')
            assert set(ref['dates'])==set(train[train.fold!=fold].date)
            for arm in ('P0','P2','Full','V2','wide'):
                if seed==17 and arm=='P0':
                    path=OUT.parent/'mission_output/weights'/f'fold{fold}_P0.pt'
                elif seed==17 and arm=='Full':
                    path=V19/'weights'/f'joint_direct_17_fold{fold}.pt'
                elif seed==17 and arm=='V2':
                    path=v16.HERE/'weights'/f'{v16.AB_PHASE}_fold{fold}.pt'
                else:path=OUT/'weights'/f'{arm}_{seed}_fold{fold}.pt'
                ck=checkpoint(path)
                for key in ('ym','ys','um','us','weights'):
                    np.testing.assert_allclose(ck['stats'][key],ref['stats'][key])
                assert ck['step']==8000 and ck['seed']==seed
                rec.append((arm,seed,fold,str(path.relative_to(OUT.parent)),8000,'sample_sha' in ck))
    pd.DataFrame(rec,columns='arm seed split checkpoint steps has_sampling_digest'.split()).to_csv(OUT/'contract_check.csv',index=False)
if __name__=='__main__':audit()
