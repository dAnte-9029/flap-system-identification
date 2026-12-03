"""Local architecture, actual history coverage, initialization and data checks."""
import json
import numpy as np
import pandas as pd
import torch
from mechanism_v21 import OUT,V20,Mechanism,FinalModel,v16
from analyze_v21 import load,args,arrays,support
from inventory import DEV

def main():
    torch.set_num_threads(1)
    torch.manual_seed(87)
    h=torch.randn(4,26,13); tape=torch.randn(4,50,7)
    ck=load('GRU-ABC',17,None).net.state_dict()
    base=FinalModel('Full',17); base.load_state_dict(ck)
    net=Mechanism('GRU-ABC',17); net.load_state_dict(ck)
    for training in (True,False):
        net.train(training); base.train(training)
        torch.testing.assert_close(net(h,tape),base(h,tape),atol=1e-6,rtol=1e-5)
    params=[]
    for arm in DEV:
        net=Mechanism(arm,17)
        e=net.base.base.enc
        g=h.detach().requires_grad_()
        ctx=e(g)[1][0] if net.encoder=='GRU' else e(g)
        grad=torch.autograd.grad(ctx.sum(),g)[0].abs().sum((0,2))
        assert torch.isfinite(grad).all() and (grad>0).all()
        n=lambda obj: sum(p.numel() for p in obj.parameters())
        variant=net.variant
        a_dim=(dict(origin=13,velocity=12,acontext=16).get(variant,52) if 'A' in net.modules_used else 0)
        dense=(dict(nodense=0,ctxonly=0,cap=0,b100=48,b200=88).get(variant,208) if 'B' in net.modules_used else 0)
        init=(16 if variant in ('ctxinit','ctxonly','cap') else 338) if 'B' in net.modules_used else 0
        archive=load(arm,17,None).net if arm in ('GRU-C','GRU-AC','GRU-BC','GRU-ABC') else net
        trainable=sum(p.numel() for p in archive.parameters() if p.requires_grad)
        params.append((arm,n(e),n(archive),trainable,n(net.head) if hasattr(net,'head') else 0,n(net.condition) if hasattr(net,'condition') else 0,a_dim,init,dense,grad.min().item()))
    pd.DataFrame(params,columns='arm encoder_params parameters trainable head_params extra_mapping_params skip_source_dim init_source_dim dense_source_dim min_time_gradient'.split()).to_csv(OUT/'tables/source_dimensions.csv',index=False)
    train=v16.roster('train');dev=v16.roster('dev').query("scope=='new_mission'")
    assert set(train.date).isdisjoint(dev.date) and set(train.flight).isdisjoint(dev.flight)
    rows=[]
    for fold in range(3):
        tr,ev=train[train.fold!=fold],train[train.fold==fold]
        assert (tr.date.nunique(),ev.date.nunique())==(8,4)
        assert set(tr.date).isdisjoint(ev.date)
        old=torch.load(v16.HERE.parent/'mission_output/weights'/f'fold{fold}_P0.pt',map_location='cpu',weights_only=False)
        full=load('GRU-ABC',17,fold)
        for attr in ('ym','ys','um','us'):
            np.testing.assert_allclose(getattr(full,attr).numpy(),old['stats'][attr],rtol=1e-6)
        clock=json.loads((v16.OUT/f'clock{fold}.json').read_text())
        assert full.delay==clock['delay'] and abs(full.gain-clock['gain'])<1e-10
        for role,df in [('train',tr),('held',ev)]:
            for day,g in df.groupby('date'): rows.append((fold,role,day,len(g),g.flight.nunique()))
    pd.DataFrame(rows,columns='fold role date windows flights'.split()).to_csv(OUT/'tables/fold_support.csv',index=False)
    print('Train/eval V20 parity, 26-position encoder gradients, fold contracts passed.')
if __name__=='__main__': main()
