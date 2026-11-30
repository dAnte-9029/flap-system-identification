"""Frozen training-gradient contributions at a common, preselected checkpoint."""
from train import *
from torch.nn import functional as F

def main():
    gpu()
    rr=rows();b,r=load(rr[(rr.split=='train')&(rr['mode']==3)])
    stats,clk=settings('D2');x,u=map(tensor,tapes(b,stats,clk,'M5'))
    weights=tensor(np.array(stats['weights'],dtype='f4'))
    frame=[];rng=np.random.default_rng(510)
    samples=[]
    for (date,flight),g in r.groupby(['date','flight']):
        ix=rng.choice(g.index,64,replace=len(g)<64)
        k=tensor(rng.integers(1,51,64))
        samples.append((date,flight,g,ix,k))
    for arm in ['D2','balanced']:
        for seed in SEEDS:
            ck=torch.load(path(f'{arm}_M5_S0_{seed}',4800),map_location='cpu',weights_only=False)
            net=make('M5').cuda();net.load_state_dict(ck['network']);net.train()
            grads=[];mass=[]
            for date,flight,g,ix,k in samples:
                a=x[ix]
                z=net(a[:,:26],u[ix]);phys=((z[:,:,:8]-a[:,26:,:8]).square().mean((0,1))*weights).mean()
                ar=torch.arange(len(ix),device='cuda')
                target=net.encode(a[ar[:,None],k[:,None]+torch.arange(26,device='cuda')])
                loss=phys+.1*(z[ar,k-1,8:]-target).square().mean()
                parts=torch.autograd.grad(loss,list(net.parameters()))
                grads.append(torch.cat([p.flatten() for p in parts]).detach().cpu().numpy())
                mass.append(ck['counts'][g.index].sum()/ck['counts'].sum())
            vec=np.array(grads)*np.array(mass)[:,None];total=vec.sum(0)
            flight_norm=np.linalg.norm(vec,axis=1)
            for j,(date,flight,g,_,_) in enumerate(samples):
                frame.append(dict(arm=arm,seed=seed,date=date,flight=flight,n=len(g),sampling_mass=mass[j],
                   weighted_norm=flight_norm[j],norm_share=flight_norm[j]/flight_norm.sum(),
                   projection_fraction=np.dot(vec[j],total)/np.dot(total,total)))
    pd.DataFrame(frame).to_csv(OUT/'gradient_contributions.csv',index=False)
if __name__=='__main__':main()
