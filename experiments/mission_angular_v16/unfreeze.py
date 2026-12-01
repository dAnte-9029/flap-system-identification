from v16 import *
def main():
    fit.gpu(); b,r=data('train');dev,dr=data('dev');training.ROOT=HERE
    for seed in SEEDS:
        c=ck(COMBINED,seed)
        for arm in ('control16','control24','limited24'):
            def factory(n,s,stats):
                is_b=n=='limited24'
                m=wrapper(AB_PHASE if is_b else COMBINED,s,stats,c['clock'])
                if n=='control16': source=c
                else:
                    parent='frozen' if is_b else 'control16'
                    source=torch.load(HERE/'weights'/f'{parent}_{s}.pt',map_location='cpu',weights_only=False)
                m.net.load_state_dict(source['network'])
                root=m.net.baseline if is_b else m.net
                root.requires_grad_(False)
                out=root.base.output
                for p in out.parameters():
                    p.requires_grad_(True)
                    mask=torch.zeros_like(p);mask[5:]=1
                    p.register_hook(lambda grad,mask=mask:grad*mask)
                return m.train()
            training.new_model=factory
            m=training.train(arm,seed,c['stats'],b,r,f'{arm}_{seed}')
            with torch.no_grad():
                args=fit.input_args(dev)
                pred=torch.cat([m(*[v[i:i+256] for v in args]) for i in range(0,len(dr),256)]).cpu().numpy()
            np.testing.assert_allclose(pred[:,:,:5],archived(COMBINED,seed)[:,:,:5],rtol=1e-5,atol=1e-5)
            np.save(PRED/f'{arm}_{seed}.npy',pred)
            print(arm,seed,flush=True)
if __name__=='__main__':main()
