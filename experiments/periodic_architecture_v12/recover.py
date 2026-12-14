"""Resume only the two interrupted FU runs from the V3 snapshots."""
from training import *
import train as v3


def resume(name):
    seed=43
    uid=make_id(name,'FU',seed)
    folder=LOCAL/'members'/uid
    assert not (folder/'complete.json').exists()
    snapshot=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
    best=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    epoch=len(snapshot['rows'])
    assert epoch=={'gru':16,'lstm':64}[name]
    gpu=study.physical_gpu(name,seed)
    device=torch.device('cuda',gpu)
    torch.cuda.set_device(device)
    base=pd.read_csv(RES/'initial.csv').set_index('id').loc[uid]
    assert str(torch.cuda.get_device_properties(gpu).uuid)==json.loads((folder/'config.json').read_text())['uuid']
    order=hashlib.sha256()
    gen=torch.Generator(device=device).manual_seed(seed)
    for _ in range(epoch):
        ix=torch.randperm(10383,generator=gen,device=device)
        order.update(torch.cat([ix,ix[:113]]).cpu().numpy().tobytes())
    assert torch.equal(gen.get_state().cpu(),snapshot['generator'].cpu())
    class Recorder:
        def __getattr__(self,key):return getattr(torch,key)
        def randperm(self,n,**kwargs):
            ix=torch.randperm(n,**kwargs)
            order.update(torch.cat([ix,ix[:256*41-n]]).cpu().numpy().tobytes())
            return ix
    def factory(model,mean,scale):
        net=construct(name,'FU',seed,mean,scale)
        assert state_hash(net)==base.initial
        return net
    v3.torch=Recorder()
    v3.member=lambda *args:folder
    v3.ExplicitPredictor=factory
    assert v3.OUT==LOCAL
    v3.fit(name,'C1',seed,100,gpu,144)
    curve=pd.read_csv(folder/'curve.csv')
    stage=json.loads((folder/'stage_144.json').read_text())
    assert stage['updates']==5904 and order.hexdigest()==base.order
    assert stage['best_epoch']>epoch
    delta=abs(curve.validation[best['epoch']-1]-best['score'])
    dump(RES/(uid+'_resume.json'),dict(epoch=epoch,prior_best_epoch=best['epoch'],prior_best_score=best['score'],
            replay_delta=delta,discarded_updates_upper=16*41,order=order.hexdigest()))
    dump(folder/'complete.json',dict(**stage,id=uid,order=order.hexdigest(),initial=base.initial,
         shared=base.shared,weight=digest(folder/'best_through_144.pt'),last=digest(folder/'epoch_144.pt')))
    print('verified',uid,stage,'replay_delta',delta,flush=True)


if __name__=='__main__':resume(sys.argv[1])
