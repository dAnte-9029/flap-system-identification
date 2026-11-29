"""Check M7 feedback isolation and shared input/initialization of the GRU pair."""
import torch
from dynamics import make, prior, MODELS


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    (train,_),stats=prior.load_split('cpu')
    h=train['x'][:16,:26]
    u=train['future'][:16]
    origin=train['origin_phase_hz'][:16]
    clock=prior.PhaseClock(stats)
    xi=clock(h,u,origin)
    tape=torch.cat((u,xi),dim=2)
    torch.manual_seed(17)
    net=make('M7')
    torch.manual_seed(17)
    base=prior.make('M0')
    original=base(h,u)
    torch.testing.assert_close(net(h,tape),original)
    net.phase_output.weight.normal_(std=.2)
    corrected=net(h,tape)
    torch.testing.assert_close(corrected[:,:,:8],original[:,:,:8]+net.phase_output(xi))
    torch.testing.assert_close(corrected[:,:,8:],original[:,:,8:])
    # Changing one feature row has no effect on later M7 physical or hidden states.
    changed=tape.clone()
    changed[:,10,3:]+=.7
    torch.testing.assert_close(net(h,changed)[:,11:],corrected[:,11:],atol=0,rtol=0)
    torch.manual_seed(17)
    plain=make('GRU')
    torch.manual_seed(17)
    augmented=make('GRUphase')
    torch.testing.assert_close(plain(h,u),augmented(h,tape),atol=1e-6,rtol=1e-6)
    u2=u.clone()
    u2[:,10:,2] += 2
    f2=clock(h,u2,origin)
    torch.testing.assert_close(xi[:,:14],f2[:,:14],atol=0,rtol=0)
    assert not torch.equal(xi[:,14:],f2[:,14:])
    for name in ('AngLinear','AngTanh'):
        torch.manual_seed(17)
        ang=make(name)
        torch.manual_seed(17)
        ref=make('M5')
        assert sum(p.numel() for p in ang.parameters())==2536
        torch.testing.assert_close(ang(h,tape),ref(h,tape),atol=2e-5,rtol=2e-5)
        ang.up.weight.normal_(std=.02)
        z=torch.cat((h[:,-1,:8],ang.encode(h)),1)
        states=[]
        for uk in tape.unbind(1):
            c=ang.down(torch.cat((z,uk),-1))
            correction=ang.up(c.tanh() if name=='AngTanh' else c)
            next_z=z+ang.base.drift(z)+ang.base.input(uk)
            next_z[:,5:8]+=correction
            states.append(next_z)
            z=next_z
        torch.testing.assert_close(ang(h,tape),torch.stack(states,1),atol=3e-5,rtol=2e-5)
    for model in MODELS:
        net=make(model)
        first=net(h,u if model=='GRU' else tape)
        second=net(h,u2 if model=='GRU' else torch.cat((u2,f2),dim=2))
        torch.testing.assert_close(first[:,:10],second[:,:10],atol=1e-6,rtol=1e-6)
    print('M7 isolation, GRU paired initialization and all eight causal rollouts passed.')


if __name__=='__main__':
    main()
