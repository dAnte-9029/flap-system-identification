"""Fixed 8,000-update training using the frozen Mission sampler, schedule and loss."""
import argparse
import json
import hashlib
import numpy as np
import torch
from backbone import v16, make, HERE
from archive import predict


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('seeds', nargs='+', type=int, choices=v16.SEEDS)
    parser.add_argument('--horizontal-rate', action='store_true')
    args=parser.parse_args()
    device=v16.fit.gpu()
    b,r=v16.data('train')
    dev,_=v16.data('dev')
    v16.training.ROOT=HERE
    v16.training.new_model=make
    for seed in args.seeds:
        baseline=v16.ck(v16.AB_PHASE,seed)
        stat=baseline['stats']
        plans,_=v16.fit.sampling_plan(r,seed,8000,False)
        digest=hashlib.sha256(np.concatenate([p[2].ravel() for p in plans.values()]).astype('<i8').tobytes()).hexdigest()
        assert digest==baseline['sample_sha']
        del plans
        for name in (('rate_direct','rate_propagation') if args.horizontal_rate else ('direct','propagation')):
            tag=f'{name}_{seed}'
            model=v16.training.train(name,seed,stat,b,r,tag)
            batch={k:v[:8] for k,v in dev.items()}
            with torch.no_grad():
                inp=v16.fit.input_args(batch)
                ref=model(*inp)
                # Re-encode the changed physical reference so the clock is checked too.
                inp[2]=inp[2].clone()
                inp[2][:,26+17:]+=1
                changed=model(*inp)
                diff=(ref[:,:17]-changed[:,:17]).abs().max().item()
                assert diff<2e-5 and (ref[:,17:]-changed[:,17:]).abs().max()>1e-5
            path=HERE/'predictions'/f'{tag}.npy'
            pred=predict(model,dev)
            assert np.isfinite(pred).all()
            np.save(path,pred)
            info=dict(parameter_count=sum(p.numel() for p in model.net.parameters()),sample_sha=digest,
                      clock=baseline['clock'],prefix_max_difference=diff,gpu=device,updates=8000)
            (HERE/'logs'/f'{tag}.json').write_text(json.dumps(info,indent=2))
            print(tag, info, flush=True)


if __name__=='__main__':
    main()
