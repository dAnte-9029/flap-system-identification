"""Generate held-date predictions with the local normalization of each expert."""
from archive import ARCH, data, fit, predict, shared
from training import train
import argparse
import numpy as np

def subset(b, ix):
    return {k:v[ix] for k,v in b.items()}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name',choices=['P0','TransformerD1'])
    name=parser.parse_args().name
    fit.gpu()
    b,r=fit.dataset('train')
    days=sorted(r.date.unique())
    r['fold']=r.date.map({d:i%3 for i,d in enumerate(days)})
    if name=='P0':
        shared('train',b,r)
    output=np.empty_like(b['y'][:,26:])
    for fold in range(3):
        held=r.fold.to_numpy()==fold
        learn=subset(b,~held)
        stats=data.fit_stats(learn)
        roster=r[~held].reset_index(drop=True)
        model=train(name,17,stats,learn,roster,f'fold{fold}_{name}')
        output[held]=predict(model,subset(b,held))
        print(name,fold,len(roster),held.sum(),flush=True)
    assert np.isfinite(output).all()
    np.save(ARCH/f'oof_{name}.npy',output)
