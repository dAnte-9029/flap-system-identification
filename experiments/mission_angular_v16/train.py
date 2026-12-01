from v16 import *
def main():
    fit.gpu()
    b,r=data('train')
    b['phase']=grid_phase(r)
    dev,dr=data('dev')
    training.ROOT=HERE
    for fold in range(3):
        train=r.fold!=fold
        sub={k:v[train] for k,v in b.items()}
        val={k:v[~train] for k,v in b.items()}
        stat=torch.load(HERE.parent/'mission_output/weights'/f'fold{fold}_P0.pt',weights_only=False,map_location='cpu')['stats']
        clock,_=fit_clock(sub,r[train])
        for name in (COMBINED,AB_PHASE):
            tag=f'{name}_fold{fold}'
            training.new_model=lambda n,s,st:wrapper(n,s,st,clock).train()
            m=training.train(name,17,stat,sub,r[train].reset_index(drop=True),tag)
            y,z=forward(m,val)
            h,_=forward(m,val,True)
            np.savez_compressed(PRED/(tag+'.npz'),pred=y,hold=h,ctx=z,rows=np.flatnonzero(~train))
            pd.Series(clock).to_json(OUT/f'clock{fold}.json',double_precision=15)
            print(tag,flush=True)
    for seed in SEEDS:
        c=ck(COMBINED,seed)
        training.new_model=lambda n,s,st:wrapper(n,s,st,c["clock"],True).train()
        m=training.train('frozen',seed,c['stats'],b,r,f'frozen_{seed}')
        y,_=forward(m,dev)
        ref=archived(COMBINED,seed)
        np.testing.assert_allclose(y[:,10:],ref[:,10:],atol=1e-5,rtol=1e-5)
        np.testing.assert_allclose(y[:,:10,:5],ref[:,:10,:5],atol=1e-5,rtol=1e-5)
        np.save(PRED/f'frozen_{seed}.npy',y)
        if seed==17:
            for name in (COMBINED,AB_PHASE):
                np.save(PRED/f'in_sample_{name}.npy',forward(original(name,seed),b)[0])
        print('frozen',seed,flush=True)
if __name__=='__main__':main()
