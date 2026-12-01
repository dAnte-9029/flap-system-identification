"""Deploy the V17 held-command correction and replay the saved development forecasts."""
import numpy as np
from e0 import HERE, V16, SEEDS, array
from hold_model import HeldCommandMemory


def load_model():
    with np.load(HERE/'weights/hold_control_response.npz') as weights:
        return HeldCommandMemory(weights)


def main():
    memory=load_model()
    with np.load(HERE/'predictions/e0.npz') as result:
        ids, target = result['rows'], result['control']
    motion=array('dev_y')[ids,:26]
    commands=array('dev_u')[ids,:27]
    phase=array('dev_phase')[ids]
    for seed in SEEDS:
        base=np.load(V16/'predictions'/f'hold_base_{seed}.npy',mmap_mode='r')
        corrected=memory.apply(base,motion,commands[:,:26],commands[:,26],phase)
        np.testing.assert_allclose(corrected[:,10:,5],base[:,10:,5]+target[:,10:],atol=1e-6)
        np.testing.assert_array_equal(corrected[:,:10],base[:,:10])
        np.testing.assert_array_equal(corrected[:,:,[0,1,2,3,4,6,7]],base[:,:,[0,1,2,3,4,6,7]])
    print(f'{len(ids)} development origins, {len(SEEDS)} seeds. Saved V17 bank reproduces E0-3.')


if __name__=='__main__':
    main()
