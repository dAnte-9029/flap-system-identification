"""CPU reconstruction against archived physical forecasts, plus matched initialization checks."""
import json
import numpy as np
import torch
from backbone import HERE, v16, network


def build_cpu(name,seed):
    net=network(name, seed)
    return v16.Predictor(net,'P2').eval()


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    dev, frame=v16.data('dev')
    indices=np.flatnonzero(frame.scope=='new_mission')[::311]
    args=[torch.from_numpy(a[indices]) for a in (
        dev['y'][:,:26], dev['head'],dev['u'],dev['phase'][:,25],dev['extra'])]
    report=[]
    for seed, prefix in ((s,p) for s in v16.SEEDS for p in ('','rate_')):
        direct=build_cpu(prefix+'direct',seed)
        recurrent=build_cpu(prefix+'propagation',seed)
        for k,v in direct.state_dict().items():
            torch.testing.assert_close(v,recurrent.state_dict()[k],rtol=0,atol=0)
        torch.testing.assert_close(direct(*args)[:,0],recurrent(*args)[:,0],rtol=1e-5,atol=1e-5)
        for name,model in [('direct',direct),('propagation',recurrent)]:
            name=prefix+name
            ck=torch.load(HERE/'weights'/f'{name}_{seed}.pt',map_location='cpu',weights_only=False)
            assert ck['step']==8000 and len(ck['dates'])==12
            model.net.load_state_dict(ck['network'])
            saved=np.load(HERE/'predictions'/f'{name}_{seed}.npy',mmap_mode='r')[indices]
            pred=model(*args).numpy()
            np.testing.assert_allclose(pred,saved,atol=5e-5,rtol=1e-5)
            report.append(dict(seed=seed,arm=name,n=len(pred),max_abs=float(np.max(np.abs(pred-saved)))))
    (HERE/'results'/'replay.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
