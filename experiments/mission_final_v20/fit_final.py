from final_model import OUT,build_arm,v16
import importlib.util
import torch
import numpy as np
import argparse
spec=importlib.util.spec_from_file_location('v19train',OUT.parent/'mission_nearfield_v19/train.py')
trainer=importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)
trainer.HERE=OUT
def run(arm,seed,fold):
    tag=f'{arm}_{seed}'+('' if fold is None else f'_fold{fold}')
    if (OUT/'predictions'/f'{tag}.npy').is_file() and (OUT/'weights'/f'{tag}.pt').is_file():
        return
    b,r=v16.data('train')
    ref,stats,clock=trainer.frozen(seed,fold)
    if fold is None:
        db,dr=v16.data('dev')
        db=trainer.take(db,np.flatnonzero(dr.scope=='new_mission'))
    else:
        db=trainer.take(b,np.flatnonzero(r.fold==fold))
        learn=np.flatnonzero(r.fold!=fold)
        b,r=trainer.take(b,learn),r.iloc[learn].reset_index(drop=True)
    net=build_arm(arm,seed).cuda()
    if arm=="P0":
        ref.variant="P0"
    if arm=="M5":
        ref.mask4.fill_(1)
    h,t=trainer.encoded(ref,b)
    y=(v16.fit.tensor(b['y'][:,26:])-ref.ym)/ref.ys
    w=v16.fit.tensor(np.asarray(stats['weights'],dtype='f4'))
    def objective(ix):
        loss=((net(h[ix],t[ix])-y[ix]).square()*w).mean()
        return loss,loss.new_zeros(())
    digest=trainer.optimize(net,r,seed,objective,tag)
    ref.net=net.eval()
    torch.save(dict(network=net.state_dict(),arm=arm,seed=seed,fold=fold,stats=stats,clock=clock,step=8000,sample_sha=digest),OUT/'weights'/f'{tag}.pt')
    np.save(OUT/'predictions'/f'{tag}.npy',trainer.predict(ref,db))
    print(tag,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arms',nargs='+')
    p.add_argument('--fold',type=int)
    p.add_argument('--seeds',nargs='+',type=int,default=[17,23,42])
    a=p.parse_args()
    for directory in ('logs','weights','predictions'):
        (OUT/directory).mkdir(exist_ok=True)
    v16.fit.gpu()
    for s in a.seeds:
        for arm in a.arms:
            run(arm,s,a.fold)
