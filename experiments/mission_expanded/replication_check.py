"""Resume the archived Adam/RNG state and compare independent deployed predictions."""
import tempfile
import shutil
import train
from train import *
from catalog import SETTINGS

def main():
    device=gpu()
    cfg=json.loads((OUT/'split.json').read_text())
    r=rows()
    b,tr=load(r[(r.split=='train')&(r['mode']==3)])
    bv,rv=dev();args=input_args(bv)
    root=HERE;out=OUT;tag='D2_M5_S0_17'
    save_writer=train.write
    with tempfile.TemporaryDirectory() as tmp:
        new=Path(tmp)
        for d in ['weights','logs','results/evaluation']:(new/d).mkdir(parents=True)
        shutil.copy2(path(tag,3200),new/'weights'/path(tag,3200).name)
        (new/'results/evaluation'/(tag+'_3200_cost.csv')).touch()
        try:
            train.HERE=new;train.OUT=new/'results';train.write=lambda *ignored: None
            training('D2','M5','S0',17,4800,b,tr,bv,rv,args)
            replica=torch.load(train.path(tag,4800),map_location='cpu',weights_only=False)
        finally:train.HERE=root;train.OUT=out;train.write=save_writer
    ck=torch.load(path(tag,4800),map_location='cpu',weights_only=False)
    d=max((v-replica['network'][k]).abs().max().item() for k,v in ck['network'].items())
    assert np.array_equal(ck['counts'],replica['counts']) and d<1e-5,d
    torch.manual_seed(17);a0=make('M5').state_dict()
    torch.manual_seed(17);b0=make('M5plain').state_dict()
    assert a0.keys()==b0.keys() and all(torch.equal(v,b0[k]) for k,v in a0.items())
    cases=[]
    for arm,name,sc in jobs():
        mixed=arm=='mixed';step=cfg['mixed_long_steps' if mixed else 'mission_long_steps']
        for seed in SEEDS:
            ck=torch.load(path(f'{arm}_{name}_{sc}_{seed}',step),weights_only=False,map_location='cpu')
            assert all(torch.isfinite(v).all() for v in ck['network'].values())
            assert int(ck['counts'].sum())==3200*32+(step-3200)*128
            assert all(int(s['step'])==step for s in ck['optimizer']['state'].values())
            net=make(name,mixed).cuda();net.load_state_dict(ck['network'])
            stat,clock=settings(arm);deploy=Deploy(net,name,arm,stat,clock).cuda().eval()
            ids=np.r_[np.flatnonzero(rv['mode'].to_numpy()==3)[:4],np.flatnonzero(rv['mode'].to_numpy()==15)[:4]]
            a=[x[ids] for x in args]
            with torch.inference_mode():
                pred=deploy(*a);aa=[z.clone() for z in a];aa[2][:,36:]+=1.;aa[4][:,36:]+=.1
                delta=(deploy(*aa)[:,:10]-pred[:,:10]).abs().max().item()
                bsmall={k:v[ids].copy() for k,v in bv.items()}
                x,u=tapes(bsmall,stat,clock,name,mixed)
                ref=net(tensor(x[:,:26]),tensor(u))[:,:,:8]*deploy.ys+deploy.ym
                diff=(ref-pred).abs().max().item()
            assert delta<3e-5 and diff<3e-5,(arm,name,delta,diff)
            cases.append(dict(arm=arm,model=name,schedule=sc,seed=seed,step=step,unique_windows=(ck['counts']>0).sum(),
                           samples=ck['counts'].sum(),train_s=ck['train_s'],prefix_difference=delta,deploy_training_path_difference=diff))
    pd.DataFrame(cases).to_csv(OUT/'checks_by_run.csv',index=False)
    with torch.inference_mode():
        original={k:v[:4].copy() for k,v in bv.items()}
        x,u=tapes(original,stat,clock,name,mixed)
        for key in ['y','head','phase']:original[key][:,26:]=np.nan
        xx,uu=tapes(original,stat,clock,name,mixed)
        np.testing.assert_array_equal(x[:,:26],xx[:,:26]);np.testing.assert_array_equal(u,uu)
    (OUT/'verification.json').write_text(json.dumps(dict(device=device,runs=len(cases),resume_max_parameter_diff=d,matched_affine_initialization_identical=True,
                       blocked_future_observations_input_equal=True,g0=json.loads((OUT/'baseline_check.json').read_text())),indent=2)+'\n')
if __name__=='__main__':main()
