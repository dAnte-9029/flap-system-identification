"""Exercise the two configurable V16 sources on an eligible training origin."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'mission_angular_v16'))
import neighbors


def main():
    neighbors.fit.gpu()
    b,r = neighbors.data('train')
    aux = neighbors.cache_path('MISSION_V14_TRAIN_CACHE','mission_execution_v14/cache/train.npz')
    with np.load(aux) as z:
        for name in ('actuator_servos','airspeed_validated'):
            assert z[name].shape[:2] == (len(r),26)
    frame = r[r.fold==0].groupby(['flight','segment','key']).filter(lambda g:len(g)>8)
    _, group = next(iter(frame.groupby(['flight','segment','key'])))
    group = group.sort_values('idx')
    j = np.flatnonzero(group.idx.to_numpy()[4:]-group.idx.to_numpy()[:-4]==40)[0]+4
    selected = group.iloc[[j]].reset_index(drop=True)
    c=torch.load(neighbors.HERE/'weights'/f'{neighbors.AB_PHASE}_fold0.pt',map_location='cpu',weights_only=False)
    model=neighbors.wrapper(neighbors.AB_PHASE,17,c['stats'],pd.read_json(neighbors.OUT/'clock0.json',typ='series'))
    model.net.load_state_dict(c['network'])
    v=neighbors.innovation(model,selected)
    assert v.shape==(1,26,3,8) and np.isfinite(v).all()
    print(f'V14 cache matched {len(r)} training rows; V9 innovation shape {v.shape}.')


if __name__=='__main__':
    main()
